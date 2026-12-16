"""Bounded HTTP Range access to Kaggle archives; no signed URLs in logs."""
import io, os, re, socket, time
from contextlib import contextmanager
from urllib.parse import urlparse
import requests
from urllib3.util import connection as urllib3_connection
MIB = 1024**2

@contextmanager
def ipv4_requests():
    original = urllib3_connection.allowed_gai_family
    urllib3_connection.allowed_gai_family = lambda: socket.AF_INET
    try:
        yield
    finally:
        urllib3_connection.allowed_gai_family = original

def signed_archive_url(dataset):
    # The legacy API returns a redirect to the signed archive. Do not print it.
    username = os.environ.get('KAGGLE_USERNAME') or ''
    key = os.environ.get('KAGGLE_KEY') or ''
    if not username or not key:
        raise ValueError('Missing Kaggle credentials.')
    endpoint = 'https://www.kaggle.com/api/v1/datasets/download/' + dataset
    try:
        with requests.get(endpoint, auth=(username,key), stream=True,
                          allow_redirects=False, timeout=(15,60)) as response:
            if response.status_code not in (301,302,303,307,308):
                raise RuntimeError(f'Kaggle archive endpoint returned HTTP {response.status_code}; expected a redirect.')
            target = response.headers.get('Location','')
    except requests.RequestException as exc:
        raise RuntimeError(f'Kaggle connection failed: {type(exc).__name__}') from None
    u = urlparse(target)
    if u.scheme != 'https' or u.hostname != 'storage.googleapis.com':
        raise RuntimeError('Unexpected archive host; stopped without following the redirect.')
    return target


class RemoteZip(io.BufferedIOBase):
    """Seekable HTTP Range reader; one bounded block in RAM, no local ZIP."""
    def __init__(self, url, session, callback=lambda:None, block=16*MIB):
        super().__init__()
        self.url, self.session, self.callback, self.block = url, session, callback, block
        self.pos, self.bytes_received, self.cache_start = 0, 0, -1
        self.cache, self.total, self.etag = b'', None, None
        self._fetch(0, 0)

    def _fetch(self, start, end):
        for attempt in range(4):
            try:
                self.callback()
                headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
                if self.etag:
                    headers['If-Match'] = self.etag
                with self.session.get(self.url, headers=headers, stream=True,
                                      allow_redirects=False, timeout=(15,90)) as response:
                    if response.status_code in (408,429,500,502,503,504):
                        raise requests.ConnectionError(f'HTTP {response.status_code}')
                    if response.status_code != 206:
                        raise RuntimeError(f'Archive requires HTTP Range (206), received {response.status_code}. No full ZIP downloaded.')
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                    if not match or (int(match[1]), int(match[2])) != (start,end):
                        raise RuntimeError('Unexpected Content-Range; refusing incorrect archive bytes.')
                    total = int(match[3]); etag = response.headers.get('ETag')
                    if self.total is not None and total != self.total:
                        raise RuntimeError('Archive size changed during download.')
                    if self.etag and etag and etag != self.etag:
                        raise RuntimeError('Archive revision changed during download.')
                    if response.headers.get('Content-Encoding','identity').lower() != 'identity':
                        raise RuntimeError('Unexpected content encoding for range response.')
                    self.total, self.etag = total, etag or self.etag
                    buf = bytearray()
                    for part in response.iter_content(chunk_size=MIB):
                        buf.extend(part)
                        self.bytes_received += len(part)
                        self.callback()
                        if len(buf) > end-start+1:
                            raise RuntimeError('Range response exceeded requested size.')
                    if len(buf) != end-start+1:
                        raise requests.ConnectionError('Incomplete range response')
                    return bytes(buf)
            except requests.RequestException as exc:
                if attempt == 3:
                    raise RuntimeError(f'Archive range failed after 4 attempts: {type(exc).__name__}') from None
                print(f'Network retry {attempt+1}/3 ({type(exc).__name__})', flush=True)
                time.sleep(2**attempt)
        raise RuntimeError('Unreachable')

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        if whence not in (0,1,2): raise ValueError('Invalid whence')
        p = offset + (self.pos if whence==1 else self.total if whence==2 else 0)
        if p < 0: raise ValueError('Negative seek')
        self.pos = p
        return p
    def read(self, n=-1):
        remaining = max(0,self.total-self.pos)
        n = remaining if n is None or n < 0 else min(n,remaining)
        if n > 128*MIB:
            raise RuntimeError('Refusing unbounded archive read.')
        result = bytearray()
        while n:
            if not self.cache_start <= self.pos < self.cache_start+len(self.cache):
                start = self.pos//self.block*self.block
                self.cache = self._fetch(start,min(start+self.block,self.total)-1)
                self.cache_start = start
            offset = self.pos-self.cache_start
            take = min(n,len(self.cache)-offset)
            result.extend(self.cache[offset:offset+take]); self.pos += take; n -= take
        return bytes(result)

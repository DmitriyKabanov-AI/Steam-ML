"""Public Steamworks review queries; never persist review texts or author data."""
from __future__ import annotations

from datetime import datetime, timezone, date, time as dtime
from email.utils import parsedate_to_datetime
import json
import time
import requests

URL = 'https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/'


def timestamp(day: date) -> int:
    return int(datetime.combine(day, dtime.min, tzinfo=timezone.utc).timestamp())


class SteamUnavailable(RuntimeError):
    """The app endpoint returned 404/410, not a confirmed zero."""


class SteamEmptyResponse(SteamUnavailable):
    """Repeated HTTP 200 with an empty JSON object; review counts are unknown."""


class SteamReviews:
    """Serial requests with a minimum interval; respect HTTP 429 Retry-After."""
    def __init__(self, interval: float = 1.2, retries: int = 5):
        if interval < 1:
            raise ValueError('Minimum request interval is 1 second.')
        if retries < 1:
            raise ValueError('At least one request attempt is required.')
        self.interval, self.retries = interval, retries
        self.session = requests.Session()
        self.session.headers['User-Agent'] = 'SteamLaunchRadar/1.1 (research; public Steamworks API)'
        self.last = 0.0
        self.requests = 0

    def close(self):
        self.session.close()

    def page(self, app_id: int, start: int, end: int, review_type=0, cursor='*', page_size=1):
        if not (0 < app_id < 2**32 and 0 <= start < end <= 2**32):
            raise ValueError('Invalid app ID or UTC interval')
        params = dict(appid=app_id, filter=1, languages=['all'], review_type=review_type,
                      purchase_type=1, filter_offtopic_activity=False, cursor=cursor,
                      num_per_page=page_size, date_range_start=start, date_range_end=end-1)
        empty_attempts = 0
        for attempt in range(self.retries):
            time.sleep(max(0, self.interval-(time.monotonic()-self.last)))
            self.last = time.monotonic(); self.requests += 1
            try:
                response = self.session.get(URL, params={'input_json': json.dumps(params)}, timeout=(15, 60))
            except requests.RequestException:
                if attempt+1 == self.retries:
                    raise RuntimeError(f'Steam connection failed for app {app_id}') from None
                time.sleep(min(120, 2**(attempt+1))); continue
            if response.status_code == 429 or response.status_code >= 500:
                if attempt+1 == self.retries:
                    raise RuntimeError(f'Steam HTTP {response.status_code}; checkpoint retained. Resume later.')
                delay = min(120, 2**(attempt+1))
                value = response.headers.get('Retry-After')
                if value:
                    try: delay = max(delay, float(value))
                    except ValueError:
                        try: delay = max(delay, (parsedate_to_datetime(value)-datetime.now(timezone.utc)).total_seconds())
                        except (TypeError, ValueError): pass
                print(f'Steam HTTP {response.status_code}; retry in {delay:.0f}s', flush=True)
                time.sleep(delay); continue
            if response.status_code in (404,410):
                raise SteamUnavailable(f'HTTP {response.status_code} for app {app_id}')
            if response.status_code != 200:
                raise RuntimeError(f'Steam HTTP {response.status_code} for app {app_id}; not a zero-review result')
            try:
                data = response.json()
            except ValueError as exc:
                if attempt+1 == self.retries:
                    raise RuntimeError(f'Steam app {app_id}: invalid JSON; checkpoint retained') from exc
                delay = min(120, 2**(attempt+1))
                print(f'Steam app {app_id}: invalid JSON; retry in {delay}s', flush=True)
                time.sleep(delay); continue
            if isinstance(data, dict) and 'response' in data:
                data = data['response']
            if isinstance(data, dict) and not data:
                empty_attempts += 1
                # A missing total is NOT a confirmed zero. Retry before treating
                # this as a possible app-specific unavailability.
                if empty_attempts >= 3:
                    raise SteamEmptyResponse(
                        f'HTTP 200 empty JSON after {empty_attempts} replies for app {app_id}, '
                        f'review_type={review_type}, window=[{start},{end}); label unknown')
                if attempt+1 == self.retries:
                    raise RuntimeError(f'Steam app {app_id}: retries exhausted on empty JSON; checkpoint retained')
                delay = min(120, 2**(attempt+1))
                print(f'Steam app {app_id}: empty JSON (review_type={review_type}); retry in {delay}s', flush=True)
                time.sleep(delay); continue
            if not isinstance(data, dict) or 'total_matching' not in data:
                raise ValueError(f'App {app_id}, review_type={review_type}: unexpected Steam response keys: '
                                 f'{list(data) if isinstance(data,dict) else type(data)}')
            # Protobuf JSON may omit an empty repeated field; total_matching is mandatory here.
            reviews = data.get('reviews', [])
            if not isinstance(reviews,list): raise ValueError('Invalid reviews field')
            total = data['total_matching']
            if isinstance(total,bool) or not str(total).isdigit(): raise ValueError('Invalid total_matching')
            for row in reviews:
                stamp=int(row['timestamp_created'])
                if not start <= stamp < end: raise ValueError('Steam returned a review outside the requested dates')
                vote=row.get('voted_up',False)  # protobuf bool default is false
                if not isinstance(vote,bool): raise ValueError('Invalid voted_up field')
                if review_type and vote != (review_type==1): raise ValueError('Steam ignored review_type')
            if len(reviews)>int(total) or (int(total)>0 and cursor=='*' and not reviews):
                raise ValueError('Steam total/page mismatch')
            return int(total),reviews,data.get('cursor')
        raise RuntimeError('Steam retries exhausted')

    def counts(self, app_id: int, start: int, end: int) -> tuple[int,int]:
        """Use documented query totals, not lifetime query_summary scores."""
        total,_,_=self.page(app_id,start,end,0)
        positive,_,_=self.page(app_id,start,end,1)
        negative,_,_=self.page(app_id,start,end,2)
        if total != positive+negative:
            raise RuntimeError(f'App {app_id}: inconsistent totals ({total}, {positive}, {negative}); retry later')
        return total,positive

    def check_health(self, verified_windows, exclude_app):
        """Check independent, previously verified nonempty windows after repeated empty JSON.

        A healthy control demonstrates that the API still responds to the same
        date-filtered request family. It does not prove that the target app has
        zero reviews. If no control is healthy, fail without committing the app.
        """
        for control in verified_windows:
            app = int(control['app_id'])
            if app == exclude_app or not control.get('verified'):
                continue
            try:
                total, _ = self.counts(app, int(control['start']), int(control['end_exclusive']))
            except SteamUnavailable as exc:
                print(f'Steam health control app {app} unavailable: {exc}', flush=True)
                continue
            if total > 0:
                print(f'Steam health control OK: app {app}, {total} matching reviews', flush=True)
                return
        raise RuntimeError(f'Steam health check failed after empty response for app {exclude_app}; '
                           'checkpoint retained; do not mark app as processed')

    def verify_window(self, app_id: int, start: int, end: int, cap=1500):
        """Compare summary to complete pagination on bounded, non-empty test windows."""
        total,positive=self.counts(app_id,start,end)
        if not 0 < total <= cap:
            raise ValueError(f'Probe requires 1..{cap} matching reviews; got {total}. Choose another window.')
        seen={}; cursor='*'; cursors={cursor}
        for _ in range(cap+2):
            n,rows,nxt=self.page(app_id,start,end,0,cursor,100)
            if n!=total: raise RuntimeError('Probe count changed during paging')
            if not rows: break
            for row in rows:
                rid=str(row['recommendationid']); vote=row.get('voted_up',False)
                if not rid.isdigit() or rid in seen: raise RuntimeError('Duplicate/invalid review ID in probe')
                seen[rid]=vote
            if len(seen)==total: break
            if not nxt or nxt in cursors: raise RuntimeError('Probe cursor ended or repeated prematurely')
            cursors.add(nxt); cursor=nxt
        if len(seen)!=total or sum(seen.values())!=positive:
            raise RuntimeError('Steam date-filtered summary did not match pagination')
        return {'app_id':app_id,'start':start,'end_exclusive':end,'total':total,'positive':positive,'verified':True}

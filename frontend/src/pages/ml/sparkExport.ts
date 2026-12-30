// Minimal standards-compliant XLSX (uncompressed ZIP + inline-string OOXML).
// No dependency or remote CDN is needed; strings are never interpreted as formulas.
type Cell = string | number | null | undefined;
const encoder = new TextEncoder();
export const xml = (s: string) => s.replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f]/g, '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const crcTable = Array.from({length:256}, (_, n) => {
  for (let i=0;i<8;i++) n = (n & 1) ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n >>> 0;
});
function crc32(data: Uint8Array) {
  let n=0xffffffff;
  for (const b of data) n=crcTable[(n ^ b) & 255] ^ (n >>> 8);
  return (n ^ 0xffffffff) >>> 0;
}
export function zipStored(files: Record<string,string>): Blob {
  const local: ArrayBuffer[] = [], central: ArrayBuffer[] = [];
  let offset=0, size=0, count=0;
  for (const [name,text] of Object.entries(files)) {
    const n=encoder.encode(name), d=encoder.encode(text), crc=crc32(d);
    const h=new Uint8Array(30+n.length+d.length), v=new DataView(h.buffer);
    v.setUint32(0,0x04034b50,true);v.setUint16(4,20,true);v.setUint16(12,33,true);
    v.setUint32(14,crc,true);v.setUint32(18,d.length,true);v.setUint32(22,d.length,true);v.setUint16(26,n.length,true);
    h.set(n,30);h.set(d,30+n.length);local.push(h.buffer);
    const c=new Uint8Array(46+n.length), w=new DataView(c.buffer);
    w.setUint32(0,0x02014b50,true);w.setUint16(4,20,true);w.setUint16(6,20,true);w.setUint16(14,33,true);
    w.setUint32(16,crc,true);w.setUint32(20,d.length,true);w.setUint32(24,d.length,true);w.setUint16(28,n.length,true);w.setUint32(42,offset,true);
    c.set(n,46);central.push(c.buffer);offset+=h.length;size+=c.length;count++;
  }
  const end=new ArrayBuffer(22), v=new DataView(end);
  v.setUint32(0,0x06054b50,true);v.setUint16(8,count,true);v.setUint16(10,count,true);v.setUint32(12,size,true);v.setUint32(16,offset,true);
  return new Blob([...local,...central,end],{type:'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'});
}
export function buildStageWorkbook(rows: Cell[][]): Blob {
  const base='http://schemas.openxmlformats.org/spreadsheetml/2006/main';
  const rel='http://schemas.openxmlformats.org/officeDocument/2006/relationships';
  const pkg='http://schemas.openxmlformats.org/package/2006/relationships';
  const sheet=rows.map((row,i)=>`<row r="${i+1}">${row.map((cell,j)=>{
    const ref=String.fromCharCode(65+j)+(i+1);
    if(typeof cell==='number'&&Number.isFinite(cell)) return `<c r="${ref}"><v>${cell}</v></c>`;
    if(cell==null)return `<c r="${ref}"/>`;
    return `<c r="${ref}" t="inlineStr"><is><t xml:space="preserve">${xml(String(cell))}</t></is></c>`;
  }).join('')}</row>`).join('');
  return zipStored({
    '[Content_Types].xml':'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>',
    '_rels/.rels':`<Relationships xmlns="${pkg}"><Relationship Id="rId1" Type="${rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>`,
    'xl/workbook.xml':`<workbook xmlns="${base}" xmlns:r="${rel}"><sheets><sheet name="Этапы расчёта" sheetId="1" r:id="rId1"/></sheets></workbook>`,
    'xl/_rels/workbook.xml.rels':`<Relationships xmlns="${pkg}"><Relationship Id="rId1" Type="${rel}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>`,
    'xl/worksheets/sheet1.xml':`<worksheet xmlns="${base}"><cols><col min="1" max="1" width="9" customWidth="1"/><col min="2" max="2" width="54" customWidth="1"/><col min="3" max="16" width="22" customWidth="1"/></cols><sheetData>${sheet}</sheetData><autoFilter ref="A1:P${rows.length}"/></worksheet>`,
  });
}
export function downloadStageWorkbook(rows: Cell[][]) {
  const url=URL.createObjectURL(buildStageWorkbook(rows));
  const a=document.createElement('a');a.href=url;a.download='spark-stages.xlsx';a.click();
  window.setTimeout(()=>URL.revokeObjectURL(url),1000);
}

// Multi-sheet, styled Excel export; columns and numeric types match the displayed comparison.
import { xml, zipStored } from './sparkExport';
export type WorkbookColumn = { name:string; digits?:number; percent?:boolean; width?:number };
export type WorkbookRow = { cells:(number|string|undefined|null)[]; leader?:boolean; best?:boolean[] };
export type WorkbookSheet = { name:string; title:string; columns:WorkbookColumn[]; rows:WorkbookRow[] };
const NS='http://schemas.openxmlformats.org/spreadsheetml/2006/main';
const REL='http://schemas.openxmlformats.org/officeDocument/2006/relationships';
const PKG='http://schemas.openxmlformats.org/package/2006/relationships';
function columnName(n:number) {
  let s=''; for(let x=n+1;x>0;x=Math.floor((x-1)/26)) s=String.fromCharCode(65+(x-1)%26)+s;
  return s;
}
const formats=[1,164,165,166,167]; // integers, 1, 2, 4 decimal places, percent
const formatIndex=(col:WorkbookColumn)=>col.percent?4:col.digits===0?0:col.digits===1?1:col.digits===2?2:3;
const esc=(v:unknown)=>xml(String(v));
const styleFor=(column:WorkbookColumn,cell:WorkbookRow['cells'][number],row:WorkbookRow,i:number,j:number)=>
  typeof cell==='number'&&Number.isFinite(cell) ? 5 + formatIndex(column)*3 + (row.best?.[j]?2:row.leader?1:0) : row.leader?4:i%2?3:0;
function cellXml(ref:string,cell:WorkbookRow['cells'][number],style:number) {
  if(typeof cell==='number'&&Number.isFinite(cell)) return `<c r="${ref}" s="${style}"><v>${cell}</v></c>`;
  if(cell==null)return `<c r="${ref}" s="${style}"/>`;
  return `<c r="${ref}" s="${style}" t="inlineStr"><is><t xml:space="preserve">${esc(cell)}</t></is></c>`;
}
const color=(rgb:string)=>`<color rgb="FF${rgb}"/>`;
const xf=(num:number,font:number,fill:number,align='left')=>`<xf numFmtId="${num}" fontId="${font}" fillId="${fill}" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="${align}" vertical="center" wrapText="1"/></xf>`;
function styles() {
  const fonts=[
    `<font><sz val="11"/>${color('16181D')}<name val="Calibri"/></font>`,
    `<font><b/><sz val="15"/>${color('FFFFFF')}<name val="Calibri"/></font>`,
    `<font><b/><sz val="11"/>${color('FFFFFF')}<name val="Calibri"/></font>`,
    `<font><b/><sz val="11"/>${color('12795B')}<name val="Calibri"/></font>`,
    `<font><b/><sz val="11"/>${color('A93609')}<name val="Calibri"/></font>`,
  ];
  const fills=['<fill><patternFill patternType="none"/></fill>','<fill><patternFill patternType="gray125"/></fill>',...['15171C','C8410F','F7F5F0','FBEAE1','E1F3E9'].map(c=>`<fill><patternFill patternType="solid"><fgColor rgb="FF${c}"/><bgColor indexed="64"/></patternFill></fill>`)];
  const cells=[xf(0,0,0),xf(0,1,2),xf(0,2,3),xf(0,0,4),xf(0,4,5),...formats.flatMap(num=>[xf(num,0,0,'right'),xf(num,0,5,'right'),xf(num,3,6,'right')])];
  return `<styleSheet xmlns="${NS}"><numFmts count="4"><numFmt numFmtId="164" formatCode="0.0"/><numFmt numFmtId="165" formatCode="0.00"/><numFmt numFmtId="166" formatCode="0.0000"/><numFmt numFmtId="167" formatCode="0.0%"/></numFmts><fonts count="${fonts.length}">${fonts.join('')}</fonts><fills count="${fills.length}">${fills.join('')}</fills><borders count="2"><border><left/><right/><top/><bottom/><diagonal/></border><border><left/><right/><top/><bottom style="thin">${color('E4E0D7')}</bottom><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="${cells.length}">${cells.join('')}</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>`;
}
function worksheet(s:WorkbookSheet) {
  const end=columnName(s.columns.length-1), last=s.rows.length+2;
  const cols=s.columns.map((c,i)=>`<col min="${i+1}" max="${i+1}" width="${c.width??Math.max(14,Math.min(24,c.name.length+4))}" customWidth="1"/>`).join('');
  const headers=s.columns.map((c,i)=>cellXml(columnName(i)+'2',c.name,2)).join('');
  const body=s.rows.map((r,i)=>{
    const row=i+3;
    return `<row r="${row}" ht="24" customHeight="1">${s.columns.map((c,j)=>cellXml(columnName(j)+row,r.cells[j],styleFor(c,r.cells[j],r,i,j))).join('')}</row>`;
  }).join('');
  const title=`<row r="1" ht="30" customHeight="1">${s.columns.map((_,i)=>cellXml(columnName(i)+'1',i===0?s.title:null,1)).join('')}</row>`;
  return `<worksheet xmlns="${NS}"><dimension ref="A1:${end}${last}"/><sheetViews><sheetView workbookViewId="0" showGridLines="0"><pane xSplit="1" ySplit="2" topLeftCell="B3" activePane="bottomRight" state="frozen"/><selection pane="bottomRight" activeCell="B3" sqref="B3"/></sheetView></sheetViews><sheetFormatPr defaultRowHeight="18"/><cols>${cols}</cols><sheetData>${title}<row r="2" ht="30" customHeight="1">${headers}</row>${body}</sheetData><autoFilter ref="A2:${end}${last}"/>${end==='A'?'':`<mergeCells count="1"><mergeCell ref="A1:${end}1"/></mergeCells>`}</worksheet>`;
}
export function buildModelWorkbook(sheets:WorkbookSheet[]):Blob {
  const files:Record<string,string>={
    '[Content_Types].xml':`<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>${sheets.map((_,i)=>`<Override PartName="/xl/worksheets/sheet${i+1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>`).join('')}</Types>`,
    '_rels/.rels':`<Relationships xmlns="${PKG}"><Relationship Id="rId1" Type="${REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>`,
    'xl/workbook.xml':`<workbook xmlns="${NS}" xmlns:r="${REL}"><bookViews><workbookView/></bookViews><sheets>${sheets.map((s,i)=>`<sheet name="${esc(s.name.slice(0,31))}" sheetId="${i+1}" r:id="rId${i+1}"/>`).join('')}</sheets></workbook>`,
    'xl/_rels/workbook.xml.rels':`<Relationships xmlns="${PKG}">${sheets.map((_,i)=>`<Relationship Id="rId${i+1}" Type="${REL}/worksheet" Target="worksheets/sheet${i+1}.xml"/>`).join('')}<Relationship Id="rId${sheets.length+1}" Type="${REL}/styles" Target="styles.xml"/></Relationships>`,
    'xl/styles.xml':styles(),
  };
  sheets.forEach((s,i)=>{files[`xl/worksheets/sheet${i+1}.xml`]=worksheet(s);});
  return zipStored(files);
}
export function downloadModelWorkbook(sheets:WorkbookSheet[]) {
  const url=URL.createObjectURL(buildModelWorkbook(sheets));
  const a=document.createElement('a');a.href=url;a.download='steam-model-comparison.xlsx';a.click();
  window.setTimeout(()=>URL.revokeObjectURL(url),1000);
}

"""Render measured metrics without fabricating missing values."""
import json
from utils.common import REPORT

from utils import telemetry

@telemetry.measured('evaluate','Формирование отчёта метрик','storage')
def main():
    m=json.loads((REPORT/'metrics.json').read_text()); lines=['# Measured metrics','', '| Model | Metric | Value |','|---|---|---:|']
    for name,values in m.items():
        for metric,value in values.items():
            if isinstance(value,(float,int)): lines.append(f'| {name} | {metric} | {value:.6g} |')
    lines+=['','## Details','```json',json.dumps(m,indent=2),'```','', '![Hit SHAP](shap_hit.png)','![Rating SHAP](shap_rating.png)']
    (REPORT/'metrics.md').write_text('\n'.join(lines))
if __name__=='__main__': main()

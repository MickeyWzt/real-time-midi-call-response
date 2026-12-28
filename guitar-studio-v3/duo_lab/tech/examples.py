import json
from fy.paths import WORK
HOME=WORK/'technique06'
def write_json(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

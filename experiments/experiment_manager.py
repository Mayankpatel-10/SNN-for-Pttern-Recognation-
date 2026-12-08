import json
from pathlib import Path
from datetime import datetime, timezone
import uuid
import csv
import os

ROOT=Path(os.getenv("LOCALAPPDATA",str(Path.home()/"AppData"/"Local")))/"NEUROSPIKE"/"experiments"
def save_experiment(result):
    ROOT.mkdir(parents=True,exist_ok=True); record={"id":uuid.uuid4().hex[:10],"created_at":datetime.now(timezone.utc).isoformat(),**result}
    (ROOT/(record["id"]+".json")).write_text(json.dumps(record,indent=2,default=str),encoding="utf-8"); return record
def list_experiments():
    ROOT.mkdir(parents=True,exist_ok=True); return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ROOT.glob("*.json"),reverse=True)]
def delete_experiment(experiment_id):
    path=ROOT/(f"{experiment_id}.json")
    if not path.resolve().is_relative_to(ROOT.resolve()): raise ValueError("Invalid experiment ID")
    path.unlink(missing_ok=True)
def export_experiments_csv(path):
    records=list_experiments()
    if not records: raise ValueError("No experiment records to export")
    keys=sorted({key for record in records for key in record})
    with open(path,"w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=keys); writer.writeheader(); writer.writerows(records)

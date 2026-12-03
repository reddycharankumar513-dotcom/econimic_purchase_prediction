"""Predict one or more customers from a CSV without target labels."""
import argparse
from pathlib import Path
import json
import joblib
import pandas as pd
from train import ROOT, MODEL

def predict_frame(df):
    schema=json.loads((ROOT/'outputs/schema.json').read_text())
    missing=set(schema['features'])-set(df.columns)
    if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    X=df[schema['features']].copy()
    for c in schema['numeric']: X[c]=pd.to_numeric(X[c],errors='raise')
    for c in schema['categorical']: X[c]=X[c].astype(object).where(X[c].notna(),float('nan'))
    model=joblib.load(MODEL)
    result=df.copy(); result['purchase_probability']=model.predict_proba(X)[:,1]; result['prediction']=(result.purchase_probability>=.5).astype(int)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('input',type=Path); parser.add_argument('--output',type=Path,default=ROOT/'outputs/new_predictions.csv'); args=parser.parse_args()
    result=predict_frame(pd.read_csv(args.input)); result.to_csv(args.output,index=False); print(result[['purchase_probability','prediction']].to_string(index=False)); print('Saved:',args.output)

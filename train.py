"""Reproducible EDA, preprocessing, training, evaluation and exports."""
from pathlib import Path
import json
import platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay, RocCurveDisplay)
import joblib
from preprocessing import IQRClipper

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/Ecommerce_Purchase_Prediction_DataSet.csv'
OUT = ROOT / 'outputs'
MODEL = ROOT / 'models/purchase_pipeline.joblib'
TARGET = 'Purchase'
ID = 'Customer_ID'
CLIP_COLUMNS = ['Age','Session_Duration_Min','Pages_Viewed','Cart_Value_INR','Discount_Percent','Days_Since_Last_Visit']

def load_data():
    df = pd.read_csv(DATA)
    assert df[TARGET].notna().all() and set(df[TARGET].unique()) == {0, 1}
    return df

def build_pipeline(X):
    num = X.select_dtypes(include='number').columns.tolist()
    cat = X.select_dtypes(exclude='number').columns.tolist()
    numerical = Pipeline([('impute', SimpleImputer(strategy='median')),
                          ('clip', IQRClipper(tuple(num.index(c) for c in CLIP_COLUMNS))),
                          ('scale', StandardScaler())])
    categorical = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                            ('encode', OneHotEncoder(handle_unknown='ignore'))])
    pre = ColumnTransformer([('num', numerical, num), ('cat', categorical, cat)])
    return Pipeline([('preprocess', pre), ('classifier', LogisticRegression(max_iter=2000, random_state=42))]), num, cat

def save_fig(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, dpi=150, bbox_inches='tight'); plt.close(fig)

def eda(df):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    missing = df.isna().sum().sort_values(ascending=False)
    missing.to_csv(OUT/'missing_values.csv', header=['missing_count'])
    df.describe(include='all').to_csv(OUT/'descriptive_statistics.csv')
    fig, ax=plt.subplots(figsize=(7.5,4)); missing[missing>0].sort_values().plot.barh(ax=ax,color='#3778a5'); ax.set(title='Missing values by feature',xlabel='Missing records'); save_fig(fig,'missing_values.png')
    fig, ax=plt.subplots(figsize=(5.5,3.5)); counts=df[TARGET].value_counts().sort_index(); ax.bar(['No purchase','Purchase'],counts,color=['#8493a3','#147d83']); ax.bar_label(ax.containers[0]); ax.set(ylabel='Customers',title='Purchase distribution'); save_fig(fig,'purchase_distribution.png')
    rates=[]
    for c in df.select_dtypes(exclude='number').columns.drop(ID):
        t=df.groupby(c,dropna=False)[TARGET].agg(['size','mean']).reset_index().rename(columns={c:'segment','size':'customers','mean':'purchase_rate'}); t.insert(0,'feature',c); rates.append(t)
    pd.concat(rates,ignore_index=True).to_csv(OUT/'segment_purchase_rates.csv',index=False)
    fig, ax=plt.subplots(figsize=(6.3,3.6)); r=df.groupby('Membership_Type')[TARGET].mean().sort_values(); r.plot.barh(ax=ax,color='#147d83'); ax.set(xlim=(0,1),xlabel='Purchase rate',title='Purchase rate by membership'); save_fig(fig,'membership_conversion.png')
    fig, axes=plt.subplots(2,3,figsize=(11,6));
    for ax,c in zip(axes.flat,CLIP_COLUMNS): ax.boxplot(df[c].dropna(),vert=False,showfliers=True); ax.set_title(c.replace('_',' ')); ax.set_yticks([])
    save_fig(fig,'outliers.png')
    corr=df.select_dtypes(include='number').corr(); corr.to_csv(OUT/'correlation.csv')
    fig,ax=plt.subplots(figsize=(9,7)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(corr)),corr.columns,rotation=90,fontsize=8); ax.set_yticks(range(len(corr)),corr.columns,fontsize=8); fig.colorbar(im,ax=ax,label='Pearson correlation'); ax.set_title('Numerical feature correlation'); save_fig(fig,'correlation.png')

def run():
    OUT.mkdir(exist_ok=True); MODEL.parent.mkdir(exist_ok=True)
    raw=load_data(); eda(raw); df=raw.drop_duplicates()
    X=df.drop(columns=[TARGET,ID]); y=df[TARGET]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    pipe,num,cat=build_pipeline(X)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    cv_auc=cross_val_score(pipe,Xtr,ytr,cv=cv,scoring='roc_auc',n_jobs=1)
    pipe.fit(Xtr,ytr); pred=pipe.predict(Xte); prob=pipe.predict_proba(Xte)[:,1]
    cm=confusion_matrix(yte,pred,labels=[0,1]); report=classification_report(yte,pred,labels=[0,1],output_dict=True,zero_division=0)
    metrics=dict(accuracy=accuracy_score(yte,pred),precision=precision_score(yte,pred,zero_division=0),recall=recall_score(yte,pred,zero_division=0),f1=f1_score(yte,pred,zero_division=0),roc_auc=roc_auc_score(yte,prob),baseline_accuracy=float(yte.mean()),cv_auc_mean=float(cv_auc.mean()),cv_auc_std=float(cv_auc.std()),train_rows=len(Xtr),test_rows=len(Xte),confusion_matrix=cm.tolist(),dataset_rows=len(raw),dataset_columns=raw.shape[1],missing_values=int(raw.isna().sum().sum()),duplicates=int(raw.duplicated().sum()),purchase_rate=float(raw[TARGET].mean()),threshold=.5)
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)); pd.DataFrame(report).T.to_csv(OUT/'classification_report.csv')
    pd.DataFrame({ID:df.loc[Xte.index,ID], 'actual':yte,'predicted':pred,'purchase_probability':prob}).to_csv(OUT/'test_predictions.csv',index=False)
    fig,ax=plt.subplots(figsize=(5.3,4.2)); ConfusionMatrixDisplay(cm,display_labels=['No purchase','Purchase']).plot(ax=ax,cmap='Blues',colorbar=False); ax.set_title('Holdout confusion matrix'); save_fig(fig,'confusion_matrix.png')
    fig,ax=plt.subplots(figsize=(5.5,4.2)); RocCurveDisplay.from_predictions(yte,prob,ax=ax,name='Logistic Regression'); ax.plot([0,1],[0,1],'--',color='gray',label='Random ranking'); ax.legend(); ax.set_title('Holdout ROC curve'); save_fig(fig,'roc_curve.png')
    pre=pipe.named_steps['preprocess']; names=pre.get_feature_names_out(); coefs=pipe.named_steps['classifier'].coef_[0]
    coef=pd.DataFrame({'feature':names,'coefficient':coefs,'odds_ratio':np.exp(coefs)}).sort_values('coefficient',ascending=False); coef.to_csv(OUT/'coefficients.csv',index=False)
    top=pd.concat([coef.head(5),coef.tail(5)]).sort_values('coefficient'); fig,ax=plt.subplots(figsize=(8,4.5)); ax.barh(top.feature,top.coefficient,color=['#bc5a51' if v<0 else '#147d83' for v in top.coefficient]); ax.axvline(0,color='gray',linewidth=.8); ax.set(title='Largest positive and negative coefficients',xlabel='Log-odds coefficient'); save_fig(fig,'coefficients.png')
    clipper=pre.named_transformers_['num'].named_steps['clip']; imputer=pre.named_transformers_['num'].named_steps['impute']; arr=imputer.transform(Xtr[num]); outliers=[]
    for c in CLIP_COLUMNS:
        i=num.index(c); outliers.append({'feature':c,'lower_bound':clipper.lower_[i],'upper_bound':clipper.upper_[i],'training_values_clipped':int(((arr[:,i]<clipper.lower_[i])|(arr[:,i]>clipper.upper_[i])).sum())})
    pd.DataFrame(outliers).to_csv(OUT/'outlier_bounds.csv',index=False)
    joblib.dump(pipe,MODEL)
    defaults={c:float(Xtr[c].median()) for c in num}; defaults.update({c:str(Xtr[c].mode().iloc[0]) for c in cat})
    schema={'features':X.columns.tolist(),'numeric':num,'categorical':cat,'defaults':defaults,'categories':{c:sorted(Xtr[c].dropna().unique().tolist()) for c in cat},'versions':{'python':platform.python_version(),'scikit-learn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'joblib':joblib.__version__}}
    (OUT/'schema.json').write_text(json.dumps(schema,indent=2))
    sample=pd.DataFrame([defaults],columns=X.columns); sample.to_csv(OUT/'example_customer.csv',index=False); sample['purchase_probability']=pipe.predict_proba(sample)[:,1]; sample['prediction']=(sample.purchase_probability>=.5).astype(int); sample.to_csv(OUT/'example_prediction.csv',index=False)
    print(json.dumps(metrics,indent=2)); return metrics

if __name__=='__main__': run()

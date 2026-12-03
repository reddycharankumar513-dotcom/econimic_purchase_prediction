"""Streamlit dashboard. Run: python -m streamlit run app.py"""
import json
import pandas as pd
import streamlit as st
from train import ROOT, OUT, MODEL
from predict import predict_frame

st.set_page_config(page_title='ShopSmart | Purchase Intelligence',page_icon='🛒',layout='wide')
st.title('ShopSmart | Purchase Intelligence')
st.caption('Sapphire IQ · Logistic Regression · E-commerce customer purchase prediction')
if not MODEL.exists():
    st.error('Trained model missing. Run python train.py first.'); st.stop()
m=json.loads((OUT/'metrics.json').read_text()); schema=json.loads((OUT/'schema.json').read_text())
tabs=st.tabs(['Overview','Explore data','Model performance','Predict customer','Batch prediction'])
with tabs[0]:
    cols=st.columns(4)
    for col,label,value in zip(cols,['Customers','Purchase rate','Holdout accuracy','ROC-AUC'],[f"{m['dataset_rows']:,}",f"{m['purchase_rate']:.1%}",f"{m['accuracy']:.2%}",f"{m['roc_auc']:.3f}"]): col.metric(label,value)
    st.write('Identify potential buyers from browsing behaviour, customer information and shopping activities.')
    st.image(str(OUT/'purchase_distribution.png'))
    st.warning('Prediction scores are estimates, not guaranteed purchases. Use for review and prioritisation; not to deny service or set individual prices.')
with tabs[1]:
    left,right=st.columns(2)
    with left: st.image(str(OUT/'missing_values.png')); st.image(str(OUT/'membership_conversion.png'))
    with right: st.image(str(OUT/'outliers.png')); st.image(str(OUT/'correlation.png'))
    st.dataframe(pd.read_csv(OUT/'segment_purchase_rates.csv'),hide_index=True,use_container_width=True)
with tabs[2]:
    cols=st.columns(5)
    for col,k in zip(cols,['accuracy','precision','recall','f1','roc_auc']): col.metric(k.replace('_',' ').title(),f"{m[k]:.3f}")
    st.write(f"Majority-class accuracy: {m['baseline_accuracy']:.1%}. Five-fold training CV AUC: {m['cv_auc_mean']:.3f} ± {m['cv_auc_std']:.3f} (SD).")
    l,r=st.columns(2); l.image(str(OUT/'confusion_matrix.png')); r.image(str(OUT/'roc_curve.png'))
    st.image(str(OUT/'coefficients.png')); st.dataframe(pd.read_csv(OUT/'classification_report.csv'),hide_index=True)
with tabs[3]:
    st.write('Enter information available before the purchase decision. Default values come from the training set.')
    with st.form('customer'):
        cols=st.columns(3); values={}
        ranges={'Age':(0.,120.),'Discount_Percent':(0.,100.),'Email_Open_Rate':(0.,1.),'Customer_Rating':(1.,5.)}
        for i,c in enumerate(schema['features']):
            with cols[i%3]:
                label=c.replace('_',' ')
                if c in schema['categorical']:
                    options=schema['categories'][c]; values[c]=st.selectbox(label,options,index=options.index(schema['defaults'][c]))
                else:
                    lo,hi=ranges.get(c,(0.,None)); values[c]=st.number_input(label,min_value=lo,max_value=hi,value=float(schema['defaults'][c]),format='%.3f')
        submitted=st.form_submit_button('Predict purchase')
    if submitted:
        result=predict_frame(pd.DataFrame([values])).iloc[0]; p=float(result.purchase_probability)
        st.metric('Estimated purchase probability',f'{p:.1%}'); st.progress(p); st.write('Prediction: **Purchase**' if result.prediction else 'Prediction: **No purchase**'); st.caption('Decision threshold: 0.50. Probability is not independently calibrated.')
with tabs[4]:
    st.download_button('Download sample CSV',(OUT/'example_customer.csv').read_bytes(),file_name='example_customer.csv',mime='text/csv')
    f=st.file_uploader('Upload customer CSV',type='csv')
    if f:
        try:
            result=predict_frame(pd.read_csv(f)); st.dataframe(result,hide_index=True); st.download_button('Download predictions',result.to_csv(index=False),'predictions.csv','text/csv')
        except Exception as exc: st.error(str(exc))

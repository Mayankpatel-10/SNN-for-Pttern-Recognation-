import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

def evaluate(y_true,y_pred):
    cm=confusion_matrix(y_true,y_pred,labels=list(range(10)))
    per_class=np.divide(cm.diagonal(),cm.sum(axis=1),out=np.zeros(10,dtype=float),where=cm.sum(axis=1)!=0)
    return {"accuracy":accuracy_score(y_true,y_pred),"precision":precision_score(y_true,y_pred,average="macro",zero_division=0),"recall":recall_score(y_true,y_pred,average="macro",zero_division=0),"f1":f1_score(y_true,y_pred,average="macro",zero_division=0),"confusion_matrix":cm.tolist(),"per_class_accuracy":per_class.tolist(),"report":classification_report(y_true,y_pred,labels=list(range(10)),zero_division=0,output_dict=True)}

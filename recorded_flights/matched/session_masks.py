"""Reconstruct silhouette features for the fresh test sample with the published crop geometry."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R/'ends'))
import extract as e
def ready():
    e.C['session']=('matched/session/manifest.csv','matched/session/trial.csv','matched/session')
    e.HERE=D
    e.extract('session')
if __name__=='__main__':ready()


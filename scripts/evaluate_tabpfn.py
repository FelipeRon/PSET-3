"""Evaluate the pretrained tabular transformer on training folds only."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mlflow
import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import StratifiedKFold, train_test_split
from tabpfn import TabPFNClassifier
import torch

from src.datos import BASE, DOCS, SEED, TARGET, dump, split
from src.experimentos import export_runs, tracking
from src.metricas import evaluate
from src.pipeline import PhysicalFeatures, preparation

URL = ('https://raw.githubusercontent.com/automl/TabPFN/tabpfn_v1/tabpfn/models_diff/'
       'prior_diff_real_checkpoint_n_0_epoch_42.cpkt')


def run():
    torch.set_num_threads(2)
    checkpoint = Path('artifacts/tabpfn/models_diff') / URL.rsplit('/', 1)[1]
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        response = requests.get(URL, timeout=90)
        response.raise_for_status()
        checkpoint.write_bytes(response.content)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != '3c9aadaeddbf51462af8c0ee4b3ca3c697890f77e92318abbb0821b75261c392':
        raise ValueError('El checkpoint de TabPFN no coincide con el utilizado en la evaluación')
    train, _, provenance = split()
    x, y = train[BASE], train[TARGET].to_numpy()
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    folds, records = [], []
    for fold, (a, b) in enumerate(cv.split(x, y), 1):
        context, _ = train_test_split(a, train_size=768, random_state=SEED+fold, stratify=y[a])
        transform = PhysicalFeatures()
        prep = preparation()
        context_x = prep.fit_transform(transform.transform(x.iloc[context]))
        validation = prep.transform(transform.transform(x.iloc[b]))
        model = TabPFNClassifier(device='cpu', base_path=str(checkpoint.parent.parent.resolve()),
                                 N_ensemble_configurations=3, seed=SEED)
        start = perf_counter()
        model.fit(context_x, y[context])
        fit_seconds = perf_counter()-start
        start = perf_counter()
        prob = np.concatenate([model.predict_proba(block)[:,1]
                               for block in np.array_split(validation, 12)])
        elapsed = perf_counter()-start
        folds.append({'fold':fold, 'context':len(context), 'validation':len(b),
                      'fit_seconds':fit_seconds,'inference_seconds':elapsed,
                      **evaluate(y[b], prob)})
        records.extend({'fold':fold,'reading_id':int(train.iloc[i].reading_id),
                        'y':int(y[i]),'probability':float(p)} for i,p in zip(b,prob))
        print(f'Fold {fold}: AP={folds[-1]["ap"]:.5f}', flush=True)
    frame = pd.DataFrame(records)
    assert len(frame) == len(train) and frame.reading_id.is_unique
    frame.to_csv(DOCS/'tabpfn_predictions.csv',index=False)
    metrics = {'cv_ap_mean':float(np.mean([f['ap'] for f in folds])),
               'cv_ap_std':float(np.std([f['ap'] for f in folds],ddof=1)),
               'cv_cost_per_1000':float(np.mean([f['cost_per_1000'] for f in folds]))}
    tracking()
    with mlflow.start_run(run_name='tabpfn_v1_context_768') as active:
        result = {'source':provenance['source'],'dataset_sha256':provenance['dataset_sha256'],
                  'checkpoint':URL,'checkpoint_sha256':digest,'package':'tabpfn==0.1.11',
                  'scope':'CV en train; contexto estratificado de 768 filas por fold; sin ajuste de pesos.',
                  'metrics':metrics,'folds':folds,'run_id':active.info.run_id}
        dump(DOCS/'tabpfn.json',result)
        mlflow.set_tags({'phase':'foundation','family':'tabpfn_v1'})
        mlflow.log_params({'seed':SEED,'context_rows':768,'dataset_sha256':provenance['dataset_sha256'],
                           'checkpoint_sha256':digest,'ensemble_configurations':3})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(DOCS/'tabpfn.json'))
        mlflow.log_artifact(str(DOCS/'tabpfn_predictions.csv'))
    export_runs()
    print(json.dumps(metrics))


if __name__ == '__main__':
    run()

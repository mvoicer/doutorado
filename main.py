import os

from run_recommender import run_recommender

# Pastas fixas usadas por run_recommender.py para salvar modelos e resultados
for folder in ('tunned_models', 'results'):
    os.makedirs('experiments/tanabe_ishibuchi/re243/' + folder, exist_ok=True)


results = run_recommender(dataframe='NSGAIII_GPD04_M3',
                          n_rec=5,                                      # int: qtd solutions to be evaluated per time
                          mcdm_method='AHP',                            # AHP
                          weights=None,
                          cost_benefit=None,
                          theta=0.5,                                    # {0-1}% float.
                          iota='kmeans',                                # rand, kmeans, agglomerative
                          zeta='euclidean',                             # cosine, euclidean, manhattan
                          ml_method='rf',                               # gbr, rf
                          date='baseline_gpd04_m3',
                          n_executions=4,                               # 4 runs per experiment, as in the paper
                          total_samples_per_rec=55)                     # 10 iterations with n_rec=5

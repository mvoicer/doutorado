# List of parameters, variables and hiperparameters used

# List of metrics to compute
metrics = ['mcdm', 'tau', 'pos', 'dbs', 'mse', 'rmse', 'r2', 'mape', 'nq']


# ML
CV = 5  # Number of cross-validations
N_TRIALS = 30  # Number of Optuna trials per tuning
SEED = 42  # Base seed. Execution k uses SEED + k
epsilon = 0.05
temp_error = 1.0
number_queries = 0

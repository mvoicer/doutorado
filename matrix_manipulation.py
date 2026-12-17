import pandas as pd
import numpy as np


def create_subsample(df_var, df_pref, nobj, index):
    """
    Summary:
        Create sub-dataframes with the features (alternatives) and target (value in the objective space).
    Parameters:
        df_var: dataframe with the variables in decision space
        df_pref: preference matrix
        nobj: number of objectives
        index: index of the selected alternatives
    Returns:
        dataframe used as input for ML methods. Concatenation of the decision variables and preferences (target)
    """
    # All ordered pairs (i, j), i != j, with i in the outer loop. Labels are positions (0..n-1).
    index = np.asarray(index)
    i = np.repeat(index, len(index))
    j = np.tile(index, len(index))
    i, j = i[i != j], j[i != j]

    # df_pref holds one n x n block per objective, side by side
    var, pref, n = df_var.to_numpy(), df_pref.to_numpy(), df_pref.shape[0]
    targets = [pref[i, j + k * n] for k in range(nobj)]
    sub_df = pd.DataFrame(np.column_stack([var[i], var[j]] + targets))
    X = sub_df.iloc[:, :-nobj]
    y = sub_df.iloc[:, -nobj:]
    return X, y


def merge_matrices(idx_N_Q, preference_matrix, ml_predicted):
    """
    Summary:
        Replace the predicted values in the preference matrix to calculate if the rankings (predicted vs preference)
        are equal or not.
    Parameters:
        idx_N_Q: N-Q index
        preference_matrix: preference matrix
        ml_predicted: y_pred (predicted) from the ML method
    Returns:
        dataframe merged with the real values and the predicted values
    """
    df_merged = preference_matrix.copy()

    # Gera as combinações do N-Q, exceto diagnonal principal
    comb_idx = []
    for i in idx_N_Q:
        for k in idx_N_Q:
            if i != k:
                comb_idx.append(tuple([i, k]))

    results = pd.DataFrame()
    x = 0
    for k in range(0, df_merged.shape[1], df_merged.shape[0]):
        m = df_merged.iloc[:, k:k+df_merged.shape[0]].to_numpy()

        for i, idx in enumerate(comb_idx):
            m[idx] = ml_predicted.values[i, x]
        x += 1
        m = pd.DataFrame(m)
        results = pd.concat([results, m], ignore_index=False, axis=1)
    return results

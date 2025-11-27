import numpy as np 
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
import torch
import sys
from .funs import get_M_checkpoints, get_M_shard, get_M_fullmodel

def get_scores(models: dict,
               model_name: str, model, config, path: list,
               custom_checkpoint: bool = False,
               download_model: bool = True,
               attn_type: str = "BERT") -> np.ndarray:
    """
    calculates symmetry and directionality scores for all layers of a model and updates a dictionary with the results

    parameters:
        models: dictionary to store the calculated scores and model configuration
        model_name: string representing the name of the model
        model: the model object to analyze
        config: configuration object with model parameters such as the number of hidden layers
        path: list specifying the nested attribute path to the layer weights
        custom_checkpoint: flag variable indicating whether to calculate scores from custom models or pretrained models
        download_model: flag variable indicating whether to calculate scores from a full model or a shard, default is True
        attn_type: string specifying the attention type ('BERT', 'GPT', etc.), default is 'BERT'

    returns:
        updated models dictionary with added scores and configuration for the specified model
    """
    
    parameters = model.num_parameters()

    l = config.num_hidden_layers
    scores_symmetry = np.zeros(l)
    scores_directionality = np.zeros(l)

    for layer in range(l):
        
        progress = (layer + 1) / l * 100
        sys.stdout.write(f"\r{int(progress):3}% processing layer {layer + 1}/{l}")
        sys.stdout.flush()

        if custom_checkpoint == True:
            M = get_M_checkpoints(model, path, layer)
        else:
            if download_model == True: M = get_M_fullmodel(model, config, path, layer, attn_type)
            else: M = get_M_shard(model_name, config, path, layer, attn_type)
        scores_symmetry[layer] = symmetry_score(M)
        scores_directionality[layer] = directionality_score(M)

    models[model_name] = [config, scores_symmetry, scores_directionality, [parameters, parameters]]
    
    sys.stdout.write("\r100% processing complete \n")
    sys.stdout.flush()

    return models

def symmetry_score(A):
    """ Takes a square matrix A, computes its symmetric component SYM (time complexity O(d)),
    computes the square norm of SYM and A (sum of the square of matrix entries), 
    and computes the ratio of the norms.
    """
    SYM = .5 * (A + A.T)
    score = (SYM ** 2).sum() / (A ** 2).sum() 
    return score

def directionality_score(A, num_std: int = 2):
    """ Takes a square matrix A, computes the norm of rows and columns,
    determines a threshold given by the parameter num_std, and
    computes to sum of rows and column norms that exceed the given threshold,
    and compute the normalized difference of these two sums.
    """

    row_norms = torch.norm(A, dim = 1) 
    column_norms = torch.norm(A, dim = 0) 

    row_threshold = row_norms.mean().item() + num_std * row_norms.std().item()
    col_threshold = column_norms.mean().item() + num_std * column_norms.std().item()
    row_excess = torch.sum((row_norms[row_norms > row_threshold] - row_threshold))
    col_excess = torch.sum((column_norms[column_norms > col_threshold] - col_threshold))
    
    denom_excess =  col_excess + row_excess
    if denom_excess == 0: score = 0.0
    else: score = (col_excess - row_excess) / denom_excess
    
    return score

def average_cosine_similarity(matrix):
    """
    Compute the average cosine similarity between columns and between rows
    of a square matrix.

    Parameters:
    matrix (numpy.ndarray): A square matrix (n x n)

    Returns:
    avg_col_sim (float): Average cosine similarity between columns
    avg_row_sim (float): Average cosine similarity between rows
    score (float): Explained variance score computed from PCA
    """
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Input matrix must be square.")

    # Compute cosine similarity matrices
    col_sim = cosine_similarity(matrix.T)  # Column similarity
    row_sim = cosine_similarity(matrix)    # Row similarity

    # Remove diagonal values (self-similarity is always 1)
    def extract_off_diagonal(matrix):
        return matrix[np.triu_indices_from(matrix, k=1)]  # Upper triangle excluding diagonal

    avg_col_sim = np.mean(extract_off_diagonal(col_sim))
    avg_row_sim = np.mean(extract_off_diagonal(row_sim))

    denom = avg_col_sim + avg_row_sim
    if denom == 0:
        score = 0.0
    else:
        score = (avg_col_sim - avg_row_sim) / denom

    return score

def explained_variance_score(A, max_iter: int = 100, tol: float = 1e-6):
    """
    Takes a square matrix A (as a torch.Tensor), computes the explained variance of the 
    dominant principal component from PCA when treating the columns as samples and then 
    the rows as samples, and then returns a score computed as:
    
         score = (EV_columns - EV_rows) / (EV_columns + EV_rows)
    
    Here, for columns PCA, each column is considered a sample so we pass A.T to PCA 
    (since scikit-learn expects samples as rows), and for rows PCA, we use A as-is.
    """
    # Convert A to a NumPy array (assuming A is on the CPU)
    A_np = A.cpu().numpy()

    # --------------------------
    # PCA for Columns (treat each column as a sample)
    # --------------------------
    # Transpose A so that each sample (column) becomes a row for PCA.
    pca_columns = PCA(n_components=1)
    pca_columns.fit(A_np.T)
    ev_columns = pca_columns.explained_variance_[0]

    # --------------------------
    # PCA for Rows (treat each row as a sample)
    # --------------------------
    pca_rows = PCA(n_components=1)
    pca_rows.fit(A_np)
    ev_rows = pca_rows.explained_variance_[0]

    # --------------------------
    # Compute the Normalized Difference Score
    # --------------------------
    denom = ev_columns + ev_rows
    if denom == 0:
        score = 0.0
    else:
        score = (ev_columns - ev_rows)

    return score

def compute_pca(matrix, axis = 0):
    """
    Computes PCA on the given square matrix.
    
    Parameters:
    - matrix: a numpy array (assumed square) where each row and each column
      represents a sample vector.
    - axis: 
         0 -> compute PCA treating each row as an individual data vector,
         1 -> compute PCA treating each column as an individual data vector.
         
    Returns:
    - pca: fitted PCA object containing attributes like explained_variance_ and components_
    """
    data = matrix if axis == 0 else matrix.T
    pca = PCA()
    pca.fit(data)
    return pca
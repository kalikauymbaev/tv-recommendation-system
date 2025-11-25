import numpy as np

class SimilarityComputation:
    
    def compute_degree_matrices(self, R):
        m, n = R.shape
        P = np.eye(m)
        Q = np.eye(n)
        return P, Q
    
    def compute_user_similarity_matrix(self, R, P):
        S_user = R @ R.T  # (m x m)
        np.fill_diagonal(S_user, 0)
        return S_user
    
    def compute_user_similarity_matrix_normalized(self, R, P):
        norm = np.linalg.norm(R, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        R_norm = R / norm                      # (m x n)
        S_user = R_norm @ R_norm.T             # (m x m)
        np.fill_diagonal(S_user, 0.0)
        return S_user
    
    def compute_item_similarity_matrix(self, R, Q):
        S_item = R.T @ R  # (n x n)
        np.fill_diagonal(S_item, 0)
        return S_item
    
    def compute_item_similarity_matrix_normalized(self, R, Q):
        norm = np.linalg.norm(R, axis=0, keepdims=True)
        norm[norm == 0] = 1.0
        R_norm = R / norm                      # (m x n)
        S_item = R_norm.T @ R_norm             # (n x n)
        np.fill_diagonal(S_item, 0.0)
        return S_item


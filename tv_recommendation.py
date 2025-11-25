import numpy as np
from similarity_computation import SimilarityComputation

class TVRecommendationEngine:
    
    def __init__(self):
        self.sim_computer = SimilarityComputation()
        self.R = None
        self.show_names = None
        self.P = None
        self.Q = None
        
    def load_data(self, user_shows_path, shows_path):
        self.R = np.loadtxt(user_shows_path, dtype=int)
        with open(shows_path, 'r', encoding='utf-8') as f:
            self.show_names = [line.strip() for line in f.readlines()]
        
    def preprocess_data(self):
        self.P, self.Q = self.sim_computer.compute_degree_matrices(self.R)
        
    def user_user_collaborative_filtering(self, user_idx, missing_indices):
        S_user = self.sim_computer.compute_user_similarity_matrix(self.R, self.P)  # (m x m)
        sim_vec = S_user[user_idx].astype(float)  # (m,)
        sim_vec[user_idx] = 0.0
        scores = sim_vec @ self.R  # (n,)

        return scores

    def new_user_user_collaborative_filtering(self, user_idx, missing_indices):
        S_user = self.sim_computer.compute_user_similarity_matrix_normalized(self.R, self.P)
        sim_vec = S_user[user_idx]                          # (m,)
        numer = sim_vec @ self.R                             # (n,)
        denom = np.abs(sim_vec) @ (self.R > 0).astype(float) # (n,)
        
        scores = np.divide(
            numer, denom,
            out=np.zeros_like(numer, dtype=float),
            where=denom != 0
        )
        return scores
    
    def item_item_collaborative_filtering(self, user_idx, missing_indices):
        S_item = self.sim_computer.compute_item_similarity_matrix(self.R, self.Q)  # (n x n)
        user_profile = self.R[user_idx].astype(float)  # (n,)
        scores = S_item @ user_profile  # (n,)

        return scores

    def new_item_item_collaborative_filtering(self, user_idx, missing_indices):
        S_item = self.sim_computer.compute_item_similarity_matrix_normalized(self.R, self.Q)
        user_profile = self.R[user_idx].astype(float)
        numer = S_item @ user_profile                # (n,)
        denom = np.sum(np.abs(S_item) * user_profile[None, :], axis=1)
        
        scores = np.divide(
            numer, denom,
            out=np.zeros_like(numer, dtype=float),
            where=denom != 0
        )
        return scores


    def get_top_recommendations(self, scores, candidate_indices, top_k=5):
        candidate_scores = [(idx, scores[idx]) for idx in candidate_indices]
        candidate_scores.sort(key=lambda x: (-x[1], x[0]))
        top_items = []
        for i in range(min(top_k, len(candidate_scores))):
            item_idx, score = candidate_scores[i]
            show_name = self.show_names[item_idx]
            top_items.append((item_idx, score, show_name))
        return top_items

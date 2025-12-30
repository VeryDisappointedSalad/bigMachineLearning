import sys
import re
import pandas as pd
import numpy as np
import ast
from mpi4py import MPI
from collections import Counter
from typing import List, Any, Union, Dict

def clean_text(text: str) -> List[str]:
    """Cleans query text using the same rules as training."""
    text = re.sub(r'[^a-zA-Z\s]', '', str(text))
    return text.lower().split()

def predict_one_tree(tree: List[Any], doc_tokens: set) -> int:
    """Predicts the class for a single document using one tree."""
    # Base case: Leaf node [class_id]
    if len(tree) == 1:
        return tree[0] # [cite: 55]
    
    # Split node: [feature, left_subtree, right_subtree]
    feature, left_tree, right_tree = tree # [cite: 56]
    
    # Logic: If document contains feature, go right. Else, go left. 
    if feature in doc_tokens:
        return predict_one_tree(right_tree, doc_tokens)
    else:
        return predict_one_tree(left_tree, doc_tokens)

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if len(sys.argv) != 4:
        if rank == 0:
            print("Usage: mpirun -n <N> python classify.py <model_input> <query_input> <predictions_output>")
        sys.exit(1)

    model_input_base: str = sys.argv[1] # [cite: 81]
    query_file: str = sys.argv[2]      # [cite: 81]
    output_file: str = sys.argv[3]     # [cite: 81]

    # 1. Load Local Model [cite: 59]
    model_path = f"{model_input_base}_{rank}" # [cite: 85]
    local_trees: List[List[Any]] = []
    
    with open(model_path, 'r') as f:
        # First line is local vocabulary [cite: 53]
        local_vocab = f.readline().strip().split()
        # Next lines are recursive lists (one tree per line) [cite: 54]
        for line in f:
            if line.strip():
                # Use ast.literal_eval to safely parse the list string
                local_trees.append(ast.literal_eval(line.strip()))

    # 2. Load Queries (All workers read the queries) [cite: 60]
    # We use pandas for consistent parsing with training
    queries_df = pd.read_csv(query_file, header=None, names=['text'])
    
    # 3. Local Voting [cite: 61]
    # Store local votes for every query: local_votes[query_index] = [votes_list]
    num_queries = len(queries_df)
    local_votes: List[List[int]] = [[] for _ in range(num_queries)]

    for idx, row in queries_df.iterrows():
        tokens = set(clean_text(row['text']))
        for tree in local_trees:
            vote = predict_one_tree(tree, tokens)
            local_votes[idx].append(vote)

    # 4. Aggregation [cite: 16, 63]
    # Gather all votes from all workers to the master node (Rank 0)
    all_votes_gathered = comm.gather(local_votes, root=0)

    if rank == 0:
        final_predictions: List[int] = []
        
        # Process each query
        for q_idx in range(num_queries):
            query_total_votes: List[int] = []
            # Combine votes from every worker for this specific query
            for worker_votes in all_votes_gathered:
                query_total_votes.extend(worker_votes[q_idx])
            
            # Count occurrences of each class
            vote_counts = Counter(query_total_votes)
            
            # Find the maximum number of votes
            max_votes = max(vote_counts.values())
            
            # Tie-breaking: Choose class with lowest numerical ID 
            candidates = [cls for cls, count in vote_counts.items() if count == max_votes]
            final_predictions.append(min(candidates))

        # 5. Output [cite: 65]
        with open(output_file, 'w') as f:
            for pred in final_predictions:
                f.write(f"{pred}\n")

if __name__ == "__main__":
    main()
import sys
import re
import pandas as pd
import numpy as np
import ast
from mpi4py import MPI
from collections import Counter
from typing import List, Any, Union, Dict

def clean_text(text : str) -> str:

    # remove all non-letter and whitespace chacters and contert to lowercase
    text = re.sub(r'[^a-zA-Z\s]', '', str(text))
    return text.lower().split()

def predict_one_tree(tree: List[Any], doc_tokens: set) -> int:

    """Predicts the class for a single document using one tree."""

    # base case is the leaf node class id
    if len(tree) == 1:
        return tree[0]
    
    # split node
    feature, left_tree, right_tree = tree
    
    # document contains feature, go right --> else left. 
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
            print('<model_input> --> for files model_0, model_1, ... --> model')
            print('<query_input> --> name of file (no extension) with text to classify in every line.')
            print('<predictions_output> --> name of the file to save results in (for example `results`)')
        sys.exit(1)

    model_input_base: str = sys.argv[1]
    query_file: str = sys.argv[2]      
    output_file: str = sys.argv[3]     

    # load local models from model_0, ..., model_{max_rank - 1}
    model_path = f"{model_input_base}_{rank}" 
    local_trees: List[List[Any]] = []
    
    with open(model_path, 'r') as f:

        local_vocab = f.readline().strip().split()
        for line in f:
            if line.strip():
                local_trees.append(ast.literal_eval(line.strip()))

    # load all queries for all workers to read them
    queries_df = pd.read_csv(query_file, header = None, names = ['text'])
    
    # local voting in local_votes[query_index] = [votes_list]
    num_queries = len(queries_df)
    local_votes: List[List[int]] = [[] for _ in range(num_queries)]

    for idx, row in queries_df.iterrows():
        tokens = set(clean_text(row['text']))
        for tree in local_trees:
            vote = predict_one_tree(tree, tokens)
            local_votes[idx].append(vote)

    # gather all votes from all workers to the master node (Rank 0)
    all_votes_gathered = comm.gather(local_votes, root=0)

    if rank == 0:

        final_predictions: List[int] = []
        
        # process them queries
        for q_idx in range(num_queries):
            query_total_votes: List[int] = []

            # combine votes from every worker for this specific query
            for worker_votes in all_votes_gathered:
                query_total_votes.extend(worker_votes[q_idx])
            
            # maximum number of votes
            vote_counts = Counter(query_total_votes)
            max_votes = max(vote_counts.values())
            
            # choose class with lowest numerical ID for ties
            candidates = [cls for cls, count in vote_counts.items() if count == max_votes]
            final_predictions.append(min(candidates))

        with open(output_file, 'w') as f:
            for pred in final_predictions:
                f.write(f"{pred}\n")

if __name__ == "__main__":
    main()
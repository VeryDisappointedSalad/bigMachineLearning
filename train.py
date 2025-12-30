# Libraries
import pandas as pd
import numpy as np
import re
import sys
from collections import Counter
from mpi4py import MPI
from typing import List, Set, Dict, Tuple, Optional, Any, Union

# Data cleaning and shard creating
#####################
def clean_text(text : str) -> str:

    # remove all non-letter and whitespace chacters and contert to lowercase
    text = re.sub(r'[^a-zA-Z\s]', '', str(text))
    return text.lower().split()

def split_data_into_chunks(filename : str, n_shards : int):

    # load the data --> amazon_reviews_2M.csv is the original. 
    # amazon_reviews_small is a .iloc[:1000] subset of the original
    # dataset_testing.csv is specified as in the task description .pdf
    df = pd.read_csv(filename, header=None)
    
    # split into equal chunks
    chunks = np.array_split(df, n_shards)
    
    # save each chunk
    for i, chunk in enumerate(chunks):
        chunk.to_csv(f"{filename}_{i}", index = False, header = False)
#####################

# Trees
#####################
def calculate_gini(labels: List[int]) -> float:

    '''
    Calculates gini impurity 
    For a set of items S with C distinct classes, where pi is the fraction of items belonging to class i:
    Gini(S) = 1 - sum_{i=0}^{C-1} pi^2
    '''

    if len(labels) == 0:
        return 0.0
    
    counts = Counter(labels) # Counter is a Python built-in?
    total = len(labels)
    impurity = 1.0 - sum((count / total) ** 2 for count in counts.values())
    return impurity

def find_best_split(
    docs_indices: np.ndarray, 
    labels: List[int], 
    features_to_check: np.ndarray, 
    doc_word_sets: List[Set[int]], 
    epsilon: float = 1e-9) -> Tuple[Optional[int], float]:

    """Finds the feature that maximizes Gain using weighted Gini impurity
        Maximize Gain = Gini(S) - Gini_split.
    """

    best_gain = -1.0
    best_feature = None
    parent_gini = calculate_gini(labels)
    n = len(labels)
    
    for feature_idx in features_to_check:
        
        left_indices_in_batch = []
        right_indices_in_batch = []
        
        for i, doc_idx in enumerate(docs_indices):
            if feature_idx in doc_word_sets[doc_idx]:

                # feature present to the right
                right_indices_in_batch.append(i)

            else:
                #feature absent to the left
                left_indices_in_batch.append(i)
        
        if not left_indices_in_batch or not right_indices_in_batch:
            continue
            
        gini_left = calculate_gini([labels[i] for i in left_indices_in_batch])
        gini_right = calculate_gini([labels[i] for i in right_indices_in_batch])
        
        gini_split = (len(left_indices_in_batch) / n) * gini_left + (len(right_indices_in_batch) / n) * gini_right
        gain = parent_gini - gini_split
        
        # break the squarrels between undecided ties
        if gain > best_gain + epsilon:
            best_gain = gain
            best_feature = int(feature_idx)
            
    return best_feature, best_gain

def build_tree(
    indices: np.ndarray, 
    labels: List[int], 
    depth: int, 
    doc_word_sets: List[Set[int]], 
    total_features: int, 
    vocab_list: List[str], 
    epsilon: float = 1e-9
) -> List[Any]:
    
    """Traverses the tree to build the recursive list structure"""
    
    current_gini = calculate_gini(labels)
    
    # stopping ciretion are depth 10, perfect Gini, or one single class
    if depth >= 10 or current_gini < epsilon or len(set(labels)) == 1:

        majority_class = Counter(labels).most_common(1)[0][0]
        return [int(majority_class)]

    # K = sqrt(V) features
    K = int(np.floor(np.sqrt(total_features)))
    feature_candidates = np.random.choice(total_features, size = K, replace = False)

    best_f_idx, best_gain = find_best_split(indices, labels, feature_candidates, doc_word_sets)

    # stop for no gain
    if best_f_idx is None or best_gain < epsilon:
        majority_class = Counter(labels).most_common(1)[0][0]
        return [int(majority_class)]

    # partition indices for recursion
    left_indices_mask = []
    right_indices_mask = []
    for doc_idx in indices:
        if best_f_idx in doc_word_sets[doc_idx]:
            right_indices_mask.append(True)
            left_indices_mask.append(False)
        else:
            right_indices_mask.append(False)
            left_indices_mask.append(True)

    left_mask = np.array(left_indices_mask)
    right_mask = np.array(right_indices_mask)

    # recursive trees
    left_child = build_tree(
        indices[left_mask], [labels[i] for i, m in enumerate(left_mask) if m], 
        depth + 1, doc_word_sets, total_features, vocab_list
    )
    right_child = build_tree(
        indices[right_mask], [labels[i] for i, m in enumerate(right_mask) if m], 
        depth + 1, doc_word_sets, total_features, vocab_list
    )

    # [feature_name, left, right] 
    return [vocab_list[best_f_idx], left_child, right_child]
#####################

def main():

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if len(sys.argv) != 5:
        if rank == 0:
            print("Usage:\nmpirun -n <N> python train.py <dataset_path> <model_output> <n_trees> <seed>")
            print('<N> in mpirun -n <N> --> N is number of workers, seperate instances of my python script')
            print('python train.py --> the file to run')
            print('<model_output> --> the base name for the resulting model files. Each worker writes to <model_output>_<rank>')
            print('<n_trees> (T) --> Number of trees each of N workers gets')
        sys.exit(1)

    # mpirun -n <workers> python train.py <dataset_path> <model_output> <n_trees> <seed>
    dataset_path = sys.argv[1]
    model_output = sys.argv[2]
    n_trees = int(sys.argv[3])
    seed = int(sys.argv[4])

    # get shard per rank
    local_shard = f"{dataset_path}_{rank}"
    df = pd.read_csv(local_shard, header = None, names=['text', 'label'])

    local_word_counts = Counter()
    tokenized_docs = []
    
    for doc in df['text']:
        tokens = clean_text(doc)
        tokenized_docs.append(tokens)
        local_word_counts.update(tokens)
 
    # dimension reduction
    global_word_counts = comm.allreduce(local_word_counts, op = MPI.SUM)

    # no single words allowed
    global_vocab = {word for word, count in global_word_counts.items() if count > 1}
    
    local_vocab = sorted([word for word in local_word_counts if word in global_vocab])

    # write the first line in the model_rank file
    model_file_name = f"{model_output}_{rank}"
    with open(model_file_name, 'w') as f:
        f.write(" ".join(local_vocab) + "\n")

    word_to_idx = {word: i for i, word in enumerate(local_vocab)}
    num_docs = len(df)
    num_features = len(local_vocab)
    
    doc_word_sets = []
    for tokens in tokenized_docs:
        indices = {word_to_idx[token] for token in tokens if token in word_to_idx}
        doc_word_sets.append(indices)

    # training loop for T trees
    with open(model_file_name, 'a') as f:
        for i in range(n_trees):
            
            # the seed requirement
            np.random.seed(seed * 1000 * rank + i)
            
            # bootstrap sampling
            bootstrap_indices = np.random.choice(num_docs, size=num_docs, replace=True)
            sampled_labels = df['label'].iloc[bootstrap_indices].tolist()
            tree = build_tree(bootstrap_indices, sampled_labels, 0, doc_word_sets, num_features, local_vocab)
            
            f.write(str(tree).replace(" ", "") + "\n")


if __name__ == '__main__':
    #shard_data(filename = 'amazon_reviews_2M.csv', n_shards = 5)
    main()
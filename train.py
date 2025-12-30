# Libraries
import pandas as pd
import numpy as np
import re
import sys
from collections import Counter
from mpi4py import MPI
from typing import List, Set, Dict, Tuple, Optional, Any, Union

# Data cleaning and shard creating
def clean_and_tokenize(text : str) -> str:

    """Remove all non-letter and whitespace chacters and contert to lowercase"""

    text = re.sub(r'[^a-zA-Z\s]', '', str(text))
    return text.lower().split()

def shard_data(filename : str, n_shards : int):

    # Read the original 2M dataset
    # Column 0: Text, Column 1: Label [cite: 20]
    df = pd.read_csv(filename, header=None)
    
    # Split into equal chunks 
    shards = np.array_split(df, n_shards)
    
    for i, shard in enumerate(shards):
        # Save each shard with the expected suffix 
        shard.to_csv(f"{filename}_{i}", index=False, header=False)
        print(f"Created {filename}_{i} with {len(shard)} records.")


# Trees
def calculate_gini(labels: List[int]) -> float:

    """Calculates Gini impurity for a set of class labels[cite: 190]."""
    if len(labels) == 0:
        return 0.0
    counts = Counter(labels)
    total = len(labels)
    impurity = 1.0 - sum((count / total) ** 2 for count in counts.values())
    return impurity

def find_best_split(
    docs_indices: np.ndarray, 
    labels: List[int], 
    features_to_check: np.ndarray, 
    doc_word_sets: List[Set[int]], 
    epsilon: float = 1e-9) -> Tuple[Optional[int], float]:

    """Finds the feature that maximizes Gain using weighted Gini impurity[cite: 193, 194]."""
    best_gain = -1.0
    best_feature = None
    parent_gini = calculate_gini(labels)
    n = len(labels)
    
    for feature_idx in features_to_check:
        # Create masks relative to the CURRENT list of labels/docs
        left_indices_in_batch = []
        right_indices_in_batch = []
        
        for i, doc_idx in enumerate(docs_indices):
            if feature_idx in doc_word_sets[doc_idx]:
                right_indices_in_batch.append(i) # Feature Present -> Right [cite: 202]
            else:
                left_indices_in_batch.append(i)  # Feature Absent -> Left [cite: 202]
        
        if not left_indices_in_batch or not right_indices_in_batch:
            continue
            
        gini_left = calculate_gini([labels[i] for i in left_indices_in_batch])
        gini_right = calculate_gini([labels[i] for i in right_indices_in_batch])
        
        gini_split = (len(left_indices_in_batch) / n) * gini_left + (len(right_indices_in_batch) / n) * gini_right
        gain = parent_gini - gini_split
        
        # Tie-breaking: keep current best if gain is same within epsilon 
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
    """Traverses the tree in pre-order to build the recursive list structure[cite: 179, 199]."""
    
    current_gini = calculate_gini(labels)
    
    # Stopping criteria: depth 10, perfect Gini, or single class [cite: 185, 186]
    if depth >= 10 or current_gini < epsilon or len(set(labels)) == 1:
        # Leaf node: [class_id] 
        majority_class = Counter(labels).most_common(1)[0][0]
        return [int(majority_class)]

    # Select K = floor(sqrt(V)) features [cite: 180]
    K = int(np.floor(np.sqrt(total_features)))
    feature_candidates = np.random.choice(total_features, size=K, replace=False)

    best_f_idx, best_gain = find_best_split(indices, labels, feature_candidates, doc_word_sets)

    # Stop if no gain is found [cite: 187]
    if best_f_idx is None or best_gain < epsilon:
        majority_class = Counter(labels).most_common(1)[0][0]
        return [int(majority_class)]

    # Partition indices for recursion
    left_indices_mask = []
    right_indices_mask = []
    for doc_idx in indices:
        if best_f_idx in doc_word_sets[doc_idx]:
            right_indices_mask.append(True)
            left_indices_mask.append(False)
        else:
            right_indices_mask.append(False)
            left_indices_mask.append(True)

    # Convert masks to numpy arrays for easier sub-indexing
    left_mask = np.array(left_indices_mask)
    right_mask = np.array(right_indices_mask)

    # Recursive subtrees [cite: 183]
    left_child = build_tree(
        indices[left_mask], [labels[i] for i, m in enumerate(left_mask) if m], 
        depth + 1, doc_word_sets, total_features, vocab_list
    )
    right_child = build_tree(
        indices[right_mask], [labels[i] for i, m in enumerate(right_mask) if m], 
        depth + 1, doc_word_sets, total_features, vocab_list
    )

    # Split node: [feature_name, left, right] [cite: 201]
    return [vocab_list[best_f_idx], left_child, right_child]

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

    # mpirun -n <workers> python train.py <dataset_path> <model_output> <n_trees> <seed> [cite: 74]
    dataset_path = sys.argv[1]
    model_output = sys.argv[2]
    n_trees = int(sys.argv[3])
    seed = int(sys.argv[4])

    # 1. Load the specific shard for this rank [cite: 15, 78]
    local_shard = f"{dataset_path}_{rank}"
    df = pd.read_csv(local_shard, header=None, names=['text', 'label']) #[cite: 20, 21]

    # 2. Build local counts for the Global Vocabulary
    local_word_counts = Counter()
    tokenized_docs = []
    
    for doc in df['text']:
        tokens = clean_and_tokenize(doc)
        tokenized_docs.append(tokens)
        local_word_counts.update(tokens)

    # 3. Dimensionality Reduction: Collective Communication 
    # Each worker sends its local counts to all others (Allreduce)
    # Note: For 2M rows, a dictionary might be large; 
    # MPI.SUM handles merging the Counters if passed correctly.
    global_word_counts = comm.allreduce(local_word_counts, op=MPI.SUM)

    # 4. Filter words appearing only once in the entire corpus 
    global_vocab = {word for word, count in global_word_counts.items() if count > 1}
    
    # 5. Extract local vocabulary (words in this shard that exist in global_vocab) 
    # Must be sorted alphabetically for the first line of the model file 
    local_vocab = sorted([word for word in local_word_counts if word in global_vocab])

    # 6. Write the first line of the model file [cite: 51, 52]
    model_file_name = f"{model_output}_{rank}"
    with open(model_file_name, 'w') as f:
        # Space-separated local vocabulary 
        f.write(" ".join(local_vocab) + "\n")

    word_to_idx = {word: i for i, word in enumerate(local_vocab)}
    num_docs = len(df)
    num_features = len(local_vocab)
    
    # Using a numpy boolean array for speed (size: D x V)
    doc_word_sets = []
    for tokens in tokenized_docs:
        # Store indices of words present in this document
        indices = {word_to_idx[token] for token in tokens if token in word_to_idx}
        doc_word_sets.append(indices)

    # 7. Training Loop for T trees [cite: 27, 30]
    with open(model_file_name, 'a') as f:
        for i in range(n_trees):
            # Seed requirement [cite: 31]
            np.random.seed(seed * 1000 * rank + i)
            
            # Bootstrap sampling [cite: 32]
            bootstrap_indices = np.random.choice(num_docs, size=num_docs, replace=True)
            sampled_labels = df['label'].iloc[bootstrap_indices].tolist()
            
            # Build tree
            tree = build_tree(bootstrap_indices, sampled_labels, 0, doc_word_sets, num_features, local_vocab)
            
            # Save tree as recursive list [cite: 54]
            f.write(str(tree).replace(" ", "") + "\n")


if __name__ == '__main__':
    #shard_data(filename = 'amazon_reviews_2M.csv', n_shards = 5)
    main()
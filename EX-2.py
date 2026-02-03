import numpy as np
import math
import csv
def read_data(filename):
    with open(filename, 'r') as csvfile:
        datareader = csv.reader(csvfile)
        headers = next(datareader)
        traindata = [row for row in datareader]
    return np.array(headers), np.array(traindata)
class Node:
    def __init__(self, attribute=None):
        self.attribute = attribute
        self.children = []
        self.answer = None
def subtables(data, col, delete):
    values = np.unique(data[:, col])
    tables = {}
    for v in values:
        subset = data[data[:, col] == v]
        if delete:
            subset = np.delete(subset, col, axis=1)
        tables[v] = subset
    return values, tables
def entropy(labels):
    values, counts = np.unique(labels, return_counts=True)
    probs = counts / counts.sum()
    return -np.sum(probs * np.log2(probs))
def gain_ratio(data, col):
    total_entropy = entropy(data[:, -1])
    values, tables = subtables(data, col, delete=False)
    total_size = data.shape[0]
    split_entropy = 0
    intrinsic_value = 0
    for v in values:
        subset = tables[v]
        ratio = subset.shape[0] / total_size
        split_entropy += ratio * entropy(subset[:, -1])
        if ratio > 0:
            intrinsic_value -= ratio * math.log2(ratio)
    information_gain = total_entropy - split_entropy
    if intrinsic_value == 0:
        return 0
    return information_gain / intrinsic_value
def create_node(data, metadata):
    labels = data[:, -1]
    if len(np.unique(labels)) == 1:
        leaf = Node()
        leaf.answer = labels[0]
        return leaf
    if data.shape[1] == 1:
        leaf = Node()
        leaf.answer = np.unique(labels, return_counts=True)[0][
            np.argmax(np.unique(labels, return_counts=True)[1])
        ]
        return leaf
    gains = np.array([gain_ratio(data, col) for col in range(data.shape[1] - 1)])
    split = np.argmax(gains)
    node = Node(metadata[split])
    values, tables = subtables(data, split, delete=True)
    new_metadata = np.delete(metadata, split)
    for v in values:
        child = create_node(tables[v], new_metadata)
        node.children.append((v, child))
    return node
def print_tree(node, level=0):
    indent = " " * level
    if node.answer is not None:
        print(indent + "→", node.answer)
        return
    print(indent + node.attribute)
    for value, child in node.children:
        print(indent + " =", value)
        print_tree(child, level + 4)
metadata, traindata = read_data("Dataset.csv")
tree = create_node(traindata, metadata)
print_tree(tree)

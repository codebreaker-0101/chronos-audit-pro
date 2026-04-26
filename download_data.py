from datasets import load_dataset

load_dataset("pminervini/HaluEval", "qa_samples").save_to_disk("data/halueval")
load_dataset("truthful_qa", "generation").save_to_disk("data/truthfulqa")
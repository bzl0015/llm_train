from simpleTokenizerV1 import SimpleTokenizerV1
from simpleTokenizerV2 import SimpleTokenizerV2
import urllib.request
import re
from importlib.metadata import version
import tiktoken
from gptDatasetV1 import GPTDatasetV1
import torch
from torch.utils.data import Dataset, DataLoader
from embeddingLayer import EmbeddingLayer

def main():
    url = ("https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt")
    file_path = "the-verdict.txt"
    urllib.request.urlretrieve(url, file_path)

    with open("the-verdict.txt", "r", encoding='utf-8') as f:
        raw_text = f.read()
    print("Total#char = ", len(raw_text))
    #print(raw_text[:99])
    preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
    preprocessed = [item.strip() for item in preprocessed if item.strip()]
    #print(preprocessed)
    #print(len(preprocessed))
    all_words = sorted(set(preprocessed))
    vocab_size = len(all_words)
    print(vocab_size)
    vocab = {token:integer for integer, token in enumerate(all_words)}
    for i, item in enumerate(vocab.items()):
        print(item)
        if i > 10:
            break

    tokenizer = SimpleTokenizerV1(vocab)
    text = """"It's the last he painted, you know, "
    Mrs. Gisburn said with pardonable pride."""
    ids = tokenizer.encode(text)
    print(ids)
    print("tiktoken version:", version("tiktoken"))
    tokenizer = tiktoken.get_encoding("gpt2")
    text = (
            "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
            "of someunknownPlace."
            )
    integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    print(integers)
    strings = tokenizer.decode(integers)
    print(strings)
    unknown_word = "Akwirw ier"
    unknown_code = tokenizer.encode(unknown_word)
    print (unknown_code)
    unknown_strings = tokenizer.decode(unknown_code)
    print(unknown_strings)
    enc_text = tokenizer.encode(raw_text)
    print(len(enc_text))
    dataloader = create_dataloader_v1(raw_text, batch_size = 8, max_length = 4, stride = 4, shuffle = False)
    data_iter = iter(dataloader)
    first_batch = next(data_iter)
    print(first_batch)

    embeddingLayer = EmbeddingLayer(vocab_length = 50527, context_length = 4, output_dim = 256)
    embedding = embeddingLayer.getEmbedding(first_batch[0]) 


    #simple self-attention
    inputs = torch.tensor(
            [
                [0.43, 0.15, 0.89], # Your
                [0.55, 0.87, 0.66], # journey
                [0.57, 0.85, 0.64], # starts
                [0.22, 0.58, 0.33], # with
                [0.77, 0.25, 0.1], # one
                [0.05, 0.8, 0.55] # step
                ]
            )
    query = inputs[1]
    attn_scores_2 = torch.empty(inputs.shape[0])
    for i, x_i in enumerate(inputs):
        attn_scores_2[i] = torch.dot(x_i, query)
    print (attn_scores_2)

def create_dataloader_v1(txt, batch_size = 4, max_length = 256, stride = 128, shuffle = True, drop_last = True, num_workers = 0):
        tokenizer = tiktoken.get_encoding("gpt2")
        dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
        dataloader = DataLoader(
                    dataset,
                    batch_size = batch_size,
                    shuffle = shuffle,
                    drop_last = drop_last,
                    num_workers = num_workers
                )
        return dataloader


if __name__ == "__main__":
    main()


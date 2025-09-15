import torch

class EmbeddingLayer:
    def __init__(self, vocab_length, context_length, output_dim):
        self.token_embedding_layer = torch.nn.Embedding(vocab_length, output_dim)
        self.pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)
        self.context_length = context_length
        
    def __getTokenEmbedding__(self, inputs):
        return self.token_embedding_layer(inputs)
    
    def __getPosEmbedding__(self):
        return self.pos_embedding_layer(torch.arange(self.context_length))

    def getEmbedding(self, inputs):
        print ((self.__getTokenEmbedding__(inputs) + self.__getPosEmbedding__()).shape)
        return self.__getTokenEmbedding__(inputs) + self.__getPosEmbedding__()


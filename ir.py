import sentence_transformers
from sentence_transformers import SentenceTransformer, CrossEncoder
import datasets


class IR:
    def __init__(self, data_location):
        self.cross_encoder = self.load_cross_encoder()
        self.biencoder = self.load_biencoder()
        self.data = self.load_contexts_and_embeddings(data_location)

    def get_best(self, question, k=3, n=20):
        """Returns the ranking of the top k contexts evaluated by a the cross
        encoder out of the top n contexts evaluated by the biencoder. The
        ranking which is returned is in the same format as the output of
        cross_encoder.rank
        """
        question_embedding = self.biencoder.encode_query(question)
        _, examples = self.data.get_nearest_examples("embedding", question_embedding, n)
        ranking = self.cross_encoder.rank(question, examples["context"], top_k=k, return_documents=True)
        return ranking

    def load_contexts_and_embeddings(self, data_location, index_location=None):
        if index_location is None:
            index_location = data_location + "_index.faiss"
        contexts_and_embeddings = datasets.load_from_disk(data_location)
        contexts_and_embeddings.load_faiss_index("embedding", index_location)
        return contexts_and_embeddings

    def load_biencoder(self):
        return SentenceTransformer('multi-qa-mpnet-base-dot-v1')

    def load_cross_encoder(self):
        return CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

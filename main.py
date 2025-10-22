from transformers import pipeline, AutoModelForQuestionAnswering, AutoTokenizer
from ir import IR
from chatbot import QwenIRBot
import logging

# change this to logging.WARNING to see tool calls and other info
logging.basicConfig(level=logging.INFO)

system_prompt = "You are an information retrieval clerk. Interact with the user until they ask a question, then call the find_contexts_and_answers function, and present the best answer along with the corresponding supporting passage and confidence score."

schema = [
    {
        "type": "function",
        "function": {
            "name": "find_contexts_and_answers",
            "description": "Find a ranked set of supporting passages from SQuAD and corresponding supporting passages which answer the question, along with confidence scores for each answer.",
            "parameters": {
                "type": "obejct",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "A user question to lookup and answer."
                    }
                },
                "required": ["question"]
            }
        }
    }
]

def find_contexts_and_answers_builder(ir, question_answerer):
    def func(question):
        ranking = ir.get_best(question)
        answers = []
        for rank, selection in enumerate(ranking):
            answer_dict = question_answerer(question=question, context=selection["text"])
            answers.append({
                "rank": rank,
                "context": selection["text"],
                "confidence": f"{answer_dict["score"]:.2f}",
                "answer": answer_dict["answer"]
            })
        return answers
    return func

def main():

    # download the IR models and load the contexts data and index
    ir_system = IR("./data/contexts_and_embeddings")

    # load the extractive qa model. It was trained in QA.ipynb
    qa_tokenizer = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")
    qa_model = AutoModelForQuestionAnswering.from_pretrained("./distilbert-squad/checkpoint-17520")
    qa = pipeline("question-answering", tokenizer=qa_tokenizer, model=qa_model)

    functions = {
        "find_contexts_and_answers": find_contexts_and_answers_builder(ir_system, qa)
    }

    chatbot = QwenIRBot.load_qwen(system_prompt=system_prompt, schema=schema, functions=functions)
    chatbot.cli_loop()

if __name__ == "__main__":
    main()

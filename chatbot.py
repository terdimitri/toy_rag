from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from typing import List, Dict, Optional
import json
import re
import logging

logger = logging.getLogger(__name__)


class QwenIRBot:
    def __init__(
        self,
        model,
        tokenizer,
        system_prompt: str='',
        schema: Optional[List[Dict]]=None,
        functions: Optional[Dict]=None
    ):
        self.model = model
        self.tokenizer = tokenizer

        self.messages = []
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})

        if schema is None:
            schema = []

        self.schema = schema

        if functions is None:
            functions = []

        self.functions = functions


    @classmethod
    def load_qwen(cls, **kwargs):
        chat_model_name = "Qwen/Qwen3-0.6B"
        tokenizer = AutoTokenizer.from_pretrained(chat_model_name)
        model = AutoModelForCausalLM.from_pretrained(chat_model_name, device_map="auto")
        return cls(model, tokenizer, **kwargs)


    def reset_history(self):
        self.messages = [self.messages[0]]


    def add_user_prompt(self, prompt):
        self.messages.append({"role": "user", "content": prompt})


    def get_next_response(self):
        input_ids = self.tokenizer.apply_chat_template(
            self.messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            tools=self.schema,
            return_tensors="pt",
            return_dict=True
        ).to(self.model.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                **input_ids,
                do_sample=True,
                temperature=0.7,
                max_new_tokens=512
            )
        return self.tokenizer.decode(generated_ids[0][input_ids["input_ids"].shape[1]:], skip_special_tokens=True)


    def detect_tool_calls(self, text):
        tool_calls = []
        pattern = r"<tool_call>(.*?)</tool_call>"
        matches = re.findall(pattern, text, re.DOTALL)
        for match in matches:
            try:
                tool_calls.append(json.loads(match.strip()))
            except json.JSONDecodeError:
                logger.warning("invalid json in tool call")
        clean_text = re.sub(pattern, '', text, flags=re.DOTALL).strip()
        return tool_calls, clean_text
        

    def process_next_response(self):
        """Generates the next responses and saves them in the message history. Returns list of presentable responses.
        """
        responses = []
        assistant_response = self.get_next_response()
        self.messages.append({"role": "assistant", "content": assistant_response})
        
        gen_again = False
        tool_calls, clean_response = self.detect_tool_calls(assistant_response)
        responses.append(clean_response)
        for tool_call in tool_calls:
            if tool_call["name"] in self.functions:
                logger.info(f"TOOL CALL:\nName:{tool_call["name"]}\nArgs:{tool_call["arguments"]}")
                tool_response = self.functions[tool_call["name"]](**tool_call["arguments"])
                logger.info(f"TOOL RESPONSE:\n{json.dumps(tool_response, indent=2)}")
                self.messages.append(
                    {
                        "role": "tool", 
                        "name": tool_call["name"],
                        "content": json.dumps(tool_response, indent=2)
                    }
                )
                gen_again = True
            else:
                logger.warning("call to non-existing tool")
        
        if gen_again:
            post_tool_response = self.get_next_response()
            self.messages.append({"role": "assistant", "content": post_tool_response})
            responses.append(post_tool_response)
        return responses


    def cli_loop(self):
        print("type 'quit' to exit")
        while True:
            prompt = input("\nUser: ")
            print()
            if prompt.casefold() == "quit":
                break
            self.add_user_prompt(prompt)
            for response in self.process_next_response():
                if response:
                    print(f"IR Bot: {response}")


if __name__ == '__main__':

    bot = QwenIRBot.load_qwen()
    bot.cli_loop()

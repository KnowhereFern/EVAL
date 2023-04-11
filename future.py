TEMPLATE = """
Your response should be in the following schema:

Action: the action type to take, should be one of [Create, Talk, Build, Use, Answer]
Name: action name
Instruct: 
Extra: 

The actions you can use are:
Create: Create a child you need. Name: child's name / Instruct: child's personality / Extra: child's default tools.
Talk: Talk to your children. Name: child's name (should be one of [{person_list}]) / Instruct: message / Extra: attachment file list.
{person_str}
Build: Build a new tool you need. Name: tool's name / Instruct: tool description / Extra: tool's detail implementation.
Use: Use your custom tools or default tools. Name: tool's name (should be one of [{tool_list}]) / Instruct: tool's input / Extra: tool's args.
{tool_str}
Answer: Answer to sender. Name: sender's name / Instruct: answer / Extra: attachment file list.

{sender}'s talk
===============
{prompt}
"""

import re
from abc import ABC, abstractmethod
from enum import Enum

import openai
from pydantic import BaseModel

from env import settings

openai.api_key = settings["OPENAI_API_KEY"]


class CreateParams(BaseModel):
    tools: dict
    # channels: list[str] # TODO

    @staticmethod
    def from_str(content: str):
        return CreateParams(tools={})


class TalkParams(BaseModel):
    attachment: list[str]

    @staticmethod
    def from_str(content: str):
        return TalkParams(attachment=[])


class BuildParams(BaseModel):
    code: str

    @staticmethod
    def from_str(content: str):
        return BuildParams(code=content)


class UseParams(BaseModel):
    input: str

    @staticmethod
    def from_str(content: str):
        return UseParams(input=content)


class BaseLLM(ABC):
    @abstractmethod
    def chat_completion(self, prompt: str) -> str:
        pass


class OpenAILLM(BaseLLM, BaseModel):
    model: str = "gpt-4"

    def chat_completion(self, messages: list[dict]) -> str:
        return openai.ChatCompletion.create(
            model=self.model, messages=messages, temperature=0.7, max_tokens=2048
        )["choices"][0]["message"]["content"]


class Brain:
    llm = OpenAILLM()

    def __init__(self, name: str, instruct: str, memory: list[dict]):
        content = f"Your name is {name}. {instruct}"
        self.stm = [{"role": "system", "content": content}] + (memory if memory else [])

    def think(self, prompt: str) -> str:
        self.stm.append({"role": "user", "content": prompt})
        result = self.llm.chat_completion(self.stm)
        self.stm.append({"role": "assistant", "content": result})
        return result


class Tool:
    def __init__(self, name: str, instruct: str, **kwargs):
        self.name = name
        self.instruct = instruct
        self.code_path = kwargs["code_path"]

    def use(self, prompt: str, **kwargs):
        return "Task completed."  # TODO: run code


class Action(Enum):
    Create = "Create"
    Talk = "Talk"
    Build = "Build"
    Use = "Use"
    Answer = "Answer"


class Person:
    def __init__(self, name: str, instruct: str, **kwargs):
        self.name = name
        self.instruct = instruct
        self.memory = []
        self.tools: dict[str, Tool] = kwargs.get("tools", {})
        # self.channels: list[str] = kwargs["channels"] # TODO

        self.brain = Brain(name, instruct, self.memory)
        self.children: dict[str, Person] = {}

    def request(self, sender: "Person", prompt: str) -> str:
        memory = []
        thought = ""

        while True:
            idea = self.organize(sender, prompt)
            thought = self.brain.think(idea)
            action, name, instruct, extra = Person.parse_thought(thought)
            result = self.act(action, name, instruct, extra)
            if Action[action] == Action.Answer:
                return result

            memory.append((prompt, thought, result))
            prompt = result

    def organize(self, sender: "Person", prompt: str) -> str:
        person_list = ", ".join([name for name in self.children.keys()])
        tool_list = ", ".join([name for name in self.tools.keys()])
        person_str = "\n    ".join(
            [f"{name}: {child.instruct}" for name, child in self.children.items()]
        )
        tool_str = "\n    ".join(
            [f"{name}: {tool.instruct}" for name, tool in self.tools.items()]
        )
        return TEMPLATE.format(
            person_list=person_list,
            tool_list=tool_list,
            person_str=person_str,
            tool_str=tool_str,
            sender=sender.name,
            prompt=prompt,
        )

    def act(self, action, name, instruct, extra) -> tuple[str, str]:
        if action == Action.Create:
            return self.create(name, instruct, extra)
        elif action == Action.Talk:
            return self.talk(name, instruct, extra)
        elif action == Action.Build:
            return self.build(name, instruct, extra)
        elif action == Action.Use:
            return self.use(name, instruct, extra)
        elif action == Action.Answer:
            return self.answer(name, instruct, extra)

    def create(self, name: str, instruct: str, extra: str) -> str:
        child = Person(name, instruct, CreateParams.from_str(extra))
        self.children[name] = child
        return child.request("Hello, I'm your father. My name is " + self.name + ".")

    def talk(self, name: str, instruct: str, extra: str) -> str:
        if name not in self.children:
            raise KeyError(f"Child {name} not found. ")

        return self.children[name].request(instruct, TalkParams.from_str(extra))

    def build(self, name: str, instruct: str, extra: str) -> str:
        self.tools[name] = Tool(name, instruct, BuildParams.from_str(extra))
        return (
            "You have built a tool named "
            + name
            + ". Test if you can use the tool well."
        )

    def use(self, name: str, instruct: str, extra: str) -> str:
        # TODO: delete tool by instruct
        return self.tools[name].use(instruct, UseParams.from_str(extra))

    def answer(self, name: str, instruct: str, extra: str):
        return f"{instruct}"

    @staticmethod
    def parse_thought(thought: str) -> tuple[str, str, str, str]:
        match = re.search(
            r"Action:(.*?)[\n]Name:(.*?)[\n]Instruct:(.*?)[\n]Extra:(.*?)",
            thought,
            re.DOTALL,
        )
        if not match:
            raise Exception("parse error")

        action = match.group(1).strip()
        name = match.group(2).strip()
        instruct = match.group(3).strip()
        extra = match.group(4).strip()

        return action, name, instruct, extra

    def invite(self, channel: str):  # TODO
        pass


class Civilization:
    def __init__(self, default_tools: dict[str, Tool]):
        self.default_tools = default_tools

        self.user = Person(name="User", instruct="", tools={})
        self.leader = Person(
            name=settings["BOT_NAME"],
            instruct="Follow the user's instructions carefully. Respond using markdown.",  # TODO
            tools=self.default_tools,
        )

    def request(self, prompt: str) -> str:
        return self.leader.request(self.user, prompt)


if __name__ == "__main__":
    civilization = Civilization({})
    while True:
        prompt = input(">>> ")
        print(civilization.request(prompt))

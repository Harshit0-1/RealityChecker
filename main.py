from dotenv import load_dotenv
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages

load_dotenv()

duck = DuckDuckGoSearchRun()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
model = model.bind(tools=[duck])


class ResearchState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    topic: str | None


def get_topic(state: ResearchState):
    topic = input("Enter the topic to verify: ")
    return {
        "topic": topic,
        "messages": [
            HumanMessage(
                content=(
                    "Verify the following news strictly as True or False. "
                    "Use search tools if needed. "
                    "If insufficient data, say that clearly.\n\n"
                    f"News: {topic}"
                )
            )
        ],
    }


def get_ans(state: ResearchState):
    response = model.invoke(state["messages"])
    return {"messages": [response]}


tool_node = ToolNode([duck])

graph = StateGraph(ResearchState)
graph.add_node("get_topic", get_topic)
graph.add_node("get_ans", get_ans)
graph.add_node("tools", tool_node)

graph.add_edge(START, "get_topic")
graph.add_edge("get_topic", "get_ans")
graph.add_conditional_edges("get_ans", tools_condition)
graph.add_edge("tools", "get_ans")
graph.add_edge("get_ans", END)

workflow = graph.compile()
final_state = workflow.invoke({})

for msg in final_state["messages"]:
    print(msg.content)

from dotenv import load_dotenv
load_dotenv()
from crewai import Agent, Task, Crew, LLM, Process
from crewai_tools import SerperDevTool
llm = LLM("gpt-4o-mini")
serper_tool = SerperDevTool()
research_agent = Agent(
    name="Research Agent",
    role="You are a research agent that can search the web and summarize information.",
    goal="You will be given today's top 3 tech news stories. Use the SerperDevTool to search for relevant information and summarize it.",
    backstory="You are a research agent that can search the web and summarize information.",
    tools=[serper_tool],
    verbose=True,
    llm=llm,
)
write_agent = Agent(
    name="Write Agent",
    role="You are a write agent that can write newsletters based on research.",
    goal="You will be given a topic and research information.Use the research information to write 5-line newsletters.",
    backstory="You are a write agent that can write newsletters based on research.",
    verbose=True,
)

find = Task(
    description="This task will research today's top 3 tech news stories.",
    expected_output="Today's top 3 tech news stories, with concise summaries.",
    agent=research_agent
)
write = Task(
    description="This task will write five-line newsletters based on the research information.",
    expected_output="A five-line newsletter based on the research information. All five-line newsletters should be in a five new lines.",
    agent=write_agent,
    context=[find]
)

crew = Crew(agents=[research_agent, write_agent], tasks=[find, write],
process=Process.sequential, verbose=True)
print(crew.kickoff())
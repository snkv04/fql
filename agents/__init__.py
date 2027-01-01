from agents.fql import FQLAgent
from agents.fql_plan import FQLPlanAgent
from agents.ifql import IFQLAgent
from agents.ifql_plan import IFQLPlanAgent
from agents.iql import IQLAgent
from agents.iql_plan import IQLPlanAgent
from agents.rebrac import ReBRACAgent
from agents.sac import SACAgent
from agents.td3 import TD3Agent
from agents.td3_plan import TD3PlanAgent

agents = dict(
    fql=FQLAgent,
    fql_plan=FQLPlanAgent,
    ifql=IFQLAgent,
    ifql_plan=IFQLPlanAgent,
    iql=IQLAgent,
    iql_plan=IQLPlanAgent,
    rebrac=ReBRACAgent,
    sac=SACAgent,
    td3=TD3Agent,
    td3_plan=TD3PlanAgent,
)

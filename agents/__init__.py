from agents.fql import FQLAgent
from agents.fql_plan import FQLPlanAgent
from agents.ifql import IFQLAgent
from agents.iql import IQLAgent
from agents.rebrac import ReBRACAgent
from agents.sac import SACAgent
from agents.td3 import TD3Agent

agents = dict(
    fql=FQLAgent,
    fql_plan=FQLPlanAgent,
    ifql=IFQLAgent,
    iql=IQLAgent,
    rebrac=ReBRACAgent,
    sac=SACAgent,
    td3=TD3Agent,
)

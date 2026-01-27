from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage
from langchain.chat_models import init_chat_model
from typing import TypedDict
from neo4j import GraphDatabase
from dotenv import load_dotenv
from rapidfuzz import fuzz, process

import os
import csv
import yaml
import logging

load_dotenv()

with open("prompt.yml", "r") as f:
    prompts = yaml.safe_load(f)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Neo4jConnection:
    def __init__(self):
        self.driver = GraphDatabase.driver(os.getenv("NEO4J_URI"), auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD")))
        self._verify_connection()
    
    def _verify_connection(self):
        """Verify Neo4j connection is working."""
        try:
            self.driver.verify_connectivity()
            logger.info("Connected to Neo4j successfully.")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise
    
    def close(self):
        """Close the Neo4j driver connection."""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed.")
    

class SAPState(TypedDict):
    item_name: str
    vendor_name: str
    description: str
    category: str
    matched_item_code: str


api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("GOOGLE_API_KEY environment variable is not set.")

model = init_chat_model("google_genai:gemini-2.5-flash", api_key=api_key, max_tokens=500)


def item_description(state: SAPState):
    item_name = state.get("item_name", "")
    vendor_name = state.get("vendor_name", "")

    system_prompt = prompts["item_description"]["system"]
    user_prompt = prompts["item_description"]["user"].format(item_name=item_name, vendor_name=vendor_name)

    response = model.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])
    
    return {
        "description": response.content
    }


def get_similar_item(state: SAPState):
    item_name = state.get("item_name", "")
    item_names = []
    items = []
    
    try:
        with open("assets/item_list.csv", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                items.append(row)
                item_names.append(row["ItemName"])
        
        if not item_names:
            logger.warning("items_list.csv is empty")
            return {
                "ItemCode": "NO_MATCH",
                "ItemName": "NO_MATCH"
            }
        
        match = process.extractOne(
            item_name,
            item_names,
            scorer=fuzz.WRatio
        )

        logger.info(f"Fuzzy Match - Item: '{match[0]}', Score: {match[1]}, Index: {match[2]}")

        if match and match[1] >= 80:
            matched_item = {
                "ItemCode": items[match[2]]["ItemCode"],
                "ItemName": items[match[2]]["ItemName"]
            }
            logger.info(f"Matched item from CSV: {matched_item['ItemCode']} - {matched_item['ItemName']}")
        else:
            logger.info(f"No match found (score {match[1]} < 80)")
            matched_item = {
                "ItemCode": "NO_MATCH",
                "ItemName": "NO_MATCH"
            }

        return matched_item
        
    except FileNotFoundError:
        logger.error("items_list.csv not found. Skipping fuzzy matching.")
        return {
            "ItemCode": "NO_MATCH",
            "ItemName": "NO_MATCH"
        }
    except KeyError as e:
        logger.error(f"Column {e} not found in CSV. Expected columns: ItemCode, ItemName")
        return {
            "ItemCode": "NO_MATCH",
            "ItemName": "NO_MATCH"
        }


def fuzzy_conditional_node(state: SAPState):
    """Conditional node to determine next step based on fuzzy match result."""
    matched_item = get_similar_item(state)
    
    if matched_item["ItemCode"] != "NO_MATCH":
        # Good fuzzy match found, go to item code mapping
        return "map_category_through_itemcode"
    else:
        # No match, continue to category mapping
        return "category_mapping"


def category_mapping(state: SAPState):
    item_name = state.get("item_name", "")
    description = state.get("description", "")

    system_prompt = prompts["category_mapping"]["system"]
    user_prompt = prompts["category_mapping"]["user"].format(item_name=item_name, description=description)

    response = model.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])
    
    return {
        "category": response.content
    }


def get_items_by_category(category: str, neo4j_conn: Neo4jConnection) -> list[dict]:
        
        all_items = []
        # Split category by comma and clean whitespace
        category = [cat.strip() for cat in category.split(",")]

        
        with neo4j_conn.driver.session(database="neo4j") as session:
            for category_name in category:
                print(category_name)
                result = session.run('''
                    MATCH (i:Item)-[:BELONGS_TO]->(c:Category {name: $category_name})
                    RETURN i.code AS code, i.name AS name
                    ORDER BY i.code
                ''', category_name=category_name)
                
                items = [{"code": record["code"], "name": record["name"], "category": category_name} 
                        for record in result]
                all_items.extend(items)
                logger.info(f"Found {len(items)} items in category '{category_name}'")
        
        logger.info(f"Total items found across all categories: {len(all_items)}")
        return all_items


def match_item_with_llm(item_name: str, description: str, vendor_name: str, 
                       category: str, items: list[dict]) -> str: 
    
    # Format items list for the prompt
    items_list = "\n    ".join([f"{item['code']}: {item['name']}" for item in items])
    
    system_prompt = prompts["item_mapping_through_category"]["system"]
    user_prompt = prompts["item_mapping_through_category"]["user"].format(
        item_name=item_name,
        description=description,
        vendor_name=vendor_name,
        category=category,
        items_list=items_list
    )
    
    response = model.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])
    
    matched_code = response.content.strip()
    logger.info(f"LLM matched item '{item_name}' to: {matched_code}")
    
    return matched_code


def fetch_item_info(item_code: str, neo4j_conn: Neo4jConnection) -> dict:
    """
    Fetch detailed information about an item from Neo4j by its code.
    
    Args:
        item_code: The item code to fetch
        neo4j_conn: Neo4j connection instance
    
    Returns:
        Dictionary with item information or None if not found
    """
    with neo4j_conn.driver.session(database="neo4j") as session:
        result = session.run('''
            MATCH (i:Item)
            WHERE i.code = $item_code
            OPTIONAL MATCH (i)-[:BELONGS_TO]->(c:Category)
            RETURN i.code AS code, i.name AS name, 
                   collect(c.name) AS categories
        ''', item_code=item_code)
        
        record = result.single()
        if record:
            item_info = {
                "code": record["code"],
                "name": record["name"],
                "categories": record["categories"]
            }
            logger.info(f"Fetched item info for {item_code}: {item_info}")
            return item_info
        else:
            logger.warning(f"Item code {item_code} not found in database")
            return None

def map_category_through_itemcode(state: SAPState):
    """Placeholder node for mapping through item code."""
    return state

graph = StateGraph(SAPState)
graph.add_node("item_description", item_description)
graph.add_node("category_mapping", category_mapping)
graph.add_node("map_category_through_itemcode", map_category_through_itemcode)

graph.add_edge(START, "item_description")
graph.add_conditional_edges("item_description", fuzzy_conditional_node)
graph.add_edge("map_category_through_itemcode", END)
graph.add_edge("category_mapping", END)

app = graph.compile()

if __name__ == "__main__":
    neo4j_conn = Neo4jConnection()
    
    try:
        # Step 1:Generate description and map to category
        result = app.invoke({
            "item_name": "ram temt pl",
            "vendor_name": "Laxmi Steel"
        })

        print("="*80)
        print("STEP 1: DESCRIPTION & CATEGORY MAPPING")
        print("="*80)
        print(f"Item Name: {result.get('item_name')}")
        print(f"Vendor: {result.get('vendor_name')}")
        print(f"\nGenerated Description: {result.get('description')}")
        print(f"\nMapped Category: {result.get('category')}")
        
        # Step 2: Get items from the mapped category

        matched_code = get_similar_item(result)["ItemCode"]
        # result["matched_item_code"] = matched_code
        print(f"\nSimilar Item Code from CSV: {matched_code}")

        if result.get("category"):
            print("\n" + "="*80)
            print("STEP 2: FETCHING ITEMS FROM CATEGORY")
            print("="*80)
            items = get_items_by_category(result.get("category"), neo4j_conn)
            print(f"Found {len(items)} items in category '{result.get('category')}'")
            
            # Step 3: Match the item using LLM
            if items:
                print("\n" + "="*80)
                print("STEP 3: MATCHING ITEM WITH LLM")
                print("="*80)
                matched_code = match_item_with_llm(
                    item_name=result.get("item_name"),
                    description=result.get("description"),
                    vendor_name=result.get("vendor_name"),
                    category=result.get("category"),
                    items=items
                )
                print(f"Matched Item Code: {matched_code}")
                
                # Step 4: Fetch detailed information about the matched item
                if matched_code != "NO_MATCH":
                    print("\n" + "="*80)
                    print("STEP 4: FETCHING MATCHED ITEM DETAILS")
                    print("="*80)
                    item_info = fetch_item_info(matched_code, neo4j_conn)
                    if item_info:
                        print(f"Code: {item_info['code']}")
                        print(f"Name: {item_info['name']}")
                        print(f"Categories: {', '.join(item_info['categories'])}")
                    else:
                        print("Item not found in database")
                else:
                    print("\nNo matching item found in the database")
            else:
                print("No items found in the category")
                
    finally:
        neo4j_conn.close()
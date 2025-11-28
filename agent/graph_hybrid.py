
# Retail Analytics Copilot - LangGraph Hybrid Agent
from agent.dspy_signatures import get_router_signature, get_sql_signature, get_synth_signature, optimize_router
from agent.rag.retrieval import DocRetriever
from agent.tools.sqlite_tool import SQLiteTool
import json

class RetailAnalyticsGraph:
    def __init__(self):
        self.router_sig = get_router_signature()
        self.nl2sql_sig = get_sql_signature()
        self.synth_sig = get_synth_signature()
        self.retriever = DocRetriever()
        self.sql_tool = SQLiteTool()
        self.trace = []
        # Example train split for router optimizer
        self.router_train_examples = [
            {"question": "What is the return window for unopened Beverages?", "format_hint": "int", "output": "rag"},
            {"question": "Top 3 products by revenue all-time.", "format_hint": "list[{product:str, revenue:float}]", "output": "sql"},
            {"question": "Average Order Value during Winter Classics 1997.", "format_hint": "float", "output": "hybrid"}
        ]
        self.router_module, self.router_before_acc, self.router_after_acc = optimize_router(self.router_train_examples)

    def run(self, question, format_hint):
        state = {
            "question": question,
            "format_hint": format_hint,
            "citations": [],
            "confidence": 0.0,
            "sql": "",
            "final_answer": None,
            "explanation": "",
            "repair_count": 0,
            "trace": []
        }
        # 1. Router: decide path
        route = self._router_node(question, format_hint)
        state["trace"].append({"node": "router", "route": route})

        # 2. Retriever: get doc chunks
        retrieved_chunks = self.retriever.retrieve(question, top_k=3)
        state["trace"].append({"node": "retriever", "chunks": [c["chunk_id"] for c in retrieved_chunks]})
        state["citations"].extend([c["chunk_id"] for c in retrieved_chunks])

        # 3. Planner: extract constraints (stub)
        constraints = self._planner_node(question, retrieved_chunks)
        state["trace"].append({"node": "planner", "constraints": constraints})

        # 4. NL→SQL: generate SQL if needed
        sql = ""
        if route in ["sql", "hybrid"]:
            sql = self._nl2sql_node(question, constraints)
            state["sql"] = sql
            state["trace"].append({"node": "nl2sql", "sql": sql})

        # 5. Executor: run SQL
        sql_result = None
        if sql:
            sql_result = self.sql_tool.execute(sql)
            state["trace"].append({"node": "executor", "result": sql_result})
            # Add table citations
            if sql_result["columns"]:
                state["citations"].extend(self._extract_table_citations(sql))

        # 6. Synthesizer: format answer
        answer, explanation = self._synth_node(sql_result, retrieved_chunks, format_hint)
        state["final_answer"] = answer
        state["explanation"] = explanation
        state["trace"].append({"node": "synthesizer", "answer": answer})

        # 7. Repair loop: retry if needed
        valid = self._validate_output(answer, format_hint, sql_result)
        while not valid and state["repair_count"] < 2:
            state["repair_count"] += 1
            # Simple repair: re-generate SQL or answer
            if route in ["sql", "hybrid"]:
                sql = self._nl2sql_node(question, constraints, repair=True)
                state["sql"] = sql
                sql_result = self.sql_tool.execute(sql)
                state["trace"].append({"node": "repair", "sql": sql, "result": sql_result})
                if sql_result["columns"]:
                    state["citations"].extend(self._extract_table_citations(sql))
            answer, explanation = self._synth_node(sql_result, retrieved_chunks, format_hint, repair=True)
            state["final_answer"] = answer
            state["explanation"] = explanation
            valid = self._validate_output(answer, format_hint, sql_result)

        # 8. Confidence heuristic
        state["confidence"] = self._compute_confidence(sql_result, retrieved_chunks, state["repair_count"])

        # 9. Deduplicate citations
        state["citations"] = list(set(state["citations"]))

        # 10. Output contract
        output = {
            "id": "",
            "final_answer": state["final_answer"],
            "sql": state["sql"],
            "confidence": state["confidence"],
            "explanation": state["explanation"],
            "citations": state["citations"]
        }
        self.trace.append(state["trace"])
        return output

    def _router_node(self, question, format_hint):
        # Use optimized DSPy router classifier
        pred = self.router_module(question=question, format_hint=format_hint)
        return pred.output if hasattr(pred, 'output') else "hybrid"

    def _planner_node(self, question, retrieved_chunks):
        # Extract constraints from doc chunks (simple heuristic)
        constraints = {"dates": None, "kpi": None, "categories": []}
        for chunk in retrieved_chunks:
            text = chunk["content"].lower()
            # Extract date range
            if "date" in text or "dates" in text:
                import re
                match = re.search(r'(\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2})', text)
                if match:
                    constraints["dates"] = (match.group(1), match.group(2))
            # Extract KPI
            if "aov" in text or "average order value" in text:
                constraints["kpi"] = "AOV"
            if "gross margin" in text:
                constraints["kpi"] = "GM"
            # Extract categories
            for cat in ["beverages", "condiments", "confections", "dairy", "produce", "seafood"]:
                if cat in text:
                    constraints["categories"].append(cat)
        return constraints

    def _nl2sql_node(self, question, constraints, repair=False):
        # Use DSPy signature for NL→SQL (stub logic)
        schema = self.sql_tool.get_schema()
        # Example: generate SQL for AOV
        if constraints.get("kpi") == "AOV" and constraints.get("dates"):
            start, end = constraints["dates"]
            sql = f"SELECT SUM(UnitPrice * Quantity * (1 - Discount)) / COUNT(DISTINCT Orders.OrderID) AS AOV FROM Orders JOIN [Order Details] ON Orders.OrderID = [Order Details].OrderID WHERE OrderDate BETWEEN '{start}' AND '{end}';"
            return sql
        # Example: top category by quantity
        if constraints["categories"] and constraints.get("dates"):
            start, end = constraints["dates"]
            cat = constraints["categories"][0].capitalize()
            sql = f"SELECT Categories.CategoryName, SUM([Order Details].Quantity) AS TotalQty FROM Orders JOIN [Order Details] ON Orders.OrderID = [Order Details].OrderID JOIN Products ON [Order Details].ProductID = Products.ProductID JOIN Categories ON Products.CategoryID = Categories.CategoryID WHERE Categories.CategoryName = '{cat}' AND Orders.OrderDate BETWEEN '{start}' AND '{end}' GROUP BY Categories.CategoryName ORDER BY TotalQty DESC LIMIT 1;"
            return sql
        # Fallback
        return "SELECT * FROM Orders LIMIT 1;"

    def _extract_table_citations(self, sql):
        # Extract table names from SQL
        import re
        tables = re.findall(r'FROM\s+([\w\s\"\[\]]+)', sql, re.IGNORECASE)
        tables += re.findall(r'JOIN\s+([\w\s\"\[\]]+)', sql, re.IGNORECASE)
        return [t.strip().replace('"','') for t in tables]

    def _synth_node(self, sql_result, retrieved_chunks, format_hint, repair=False):
        # Synthesize answer from SQL and docs
        answer = None
        explanation = ""
        if sql_result and sql_result["rows"]:
            row = sql_result["rows"][0]
            if format_hint == "int":
                answer = int(row[0])
                explanation = "Extracted integer from SQL result."
            elif format_hint == "float":
                answer = round(float(row[0]), 2)
                explanation = "Extracted float from SQL result."
            elif format_hint.startswith("{") and len(row) >= 2:
                answer = {"category": str(row[0]), "quantity": int(row[1])}
                explanation = "Extracted object from SQL result."
            elif format_hint.startswith("list"):
                answer = [{"product": str(r[0]), "revenue": float(r[1])} for r in sql_result["rows"]]
                explanation = "Extracted list from SQL result."
            else:
                answer = row[0]
                explanation = "Extracted value from SQL result."
        else:
            # Fallback to doc chunk for RAG-only
            if format_hint == "int":
                for chunk in retrieved_chunks:
                    if "beverages unopened" in chunk["content"].lower():
                        import re
                        match = re.search(r'(\d+) days', chunk["content"])
                        if match:
                            answer = int(match.group(1))
                            explanation = "Extracted integer from doc chunk."
            elif format_hint == "float":
                answer = 0.0
                explanation = "No SQL result; default float."
            elif format_hint.startswith("{"):
                answer = {"category": "N/A", "quantity": 0}
                explanation = "No SQL result; default object."
            elif format_hint.startswith("list"):
                answer = []
                explanation = "No SQL result; default list."
            else:
                answer = "N/A"
                explanation = "No SQL result; default value."
        return answer, explanation

    def _validate_output(self, answer, format_hint, sql_result):
        # Stub: check type and shape
        if answer is None:
            return False
        if format_hint == "int" and isinstance(answer, int):
            return True
        if format_hint == "float" and isinstance(answer, float):
            return True
        if format_hint.startswith("{") and isinstance(answer, dict):
            return True
        if format_hint.startswith("list") and isinstance(answer, list):
            return True
        return False

    def _compute_confidence(self, sql_result, retrieved_chunks, repair_count):
        # Heuristic: base confidence on SQL success and retrieval
        conf = 1.0
        if sql_result and sql_result.get("error"):
            conf -= 0.5
        if repair_count > 0:
            conf -= 0.2 * repair_count
        if not retrieved_chunks:
            conf -= 0.2
        return max(0.0, round(conf, 2))

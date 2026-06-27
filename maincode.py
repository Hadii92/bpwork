import os
import sys
import json
import subprocess
import pandas as pd
import re
from typing import List
from pydantic import BaseModel, Field
from crewai import LLM, Agent, Task, Crew
from crewai.flow.flow import Flow, listen, start
import litellm

OLLAMA_BASE_URL = "http://localhost:11434"
HOST_DATA_PATH = "/workspace/agent_folder"

llm_32b = LLM(
    model="ollama/qwen2.5-coder:32b",
    base_url=OLLAMA_BASE_URL,
    temperature=0.1,
    timeout=1200,
)


def call_llm(messages: list, temperature: float = 0.2) -> str:
    response = litellm.completion(
        model="ollama/qwen2.5-coder:32b",
        messages=messages,
        api_base=OLLAMA_BASE_URL,
        temperature=0.2,
        timeout=1200,
    )
    return response.choices[0].message.content.strip()


def execute_python(code: str) -> str:
    clean_code = re.sub(r"```python\n?|```", "", code).strip()

    try:
        result = subprocess.run(
            [sys.executable, "-c", clean_code],
            capture_output=True,
            text=True,
            timeout=1200,
        )

        output = result.stdout

        if result.stderr:
            output += f"\nSTDERR:\n{result.stderr}"

        if result.returncode != 0:
            output += f"\n[EXIT CODE {result.returncode}]"

        return output

    except subprocess.TimeoutExpired:
        return "Error: timed out (1200s)."

    except Exception as e:
        return f"System Error: {e}"


def extract_code(text: str) -> str:
    match = re.search(r"```python\n?(.*?)```", text, re.DOTALL)

    if match:
        return match.group(1).strip()

    return text.strip()


class JudgeOutput(BaseModel):
    eda_analysis: str = Field(..., description="Brief step-by-step analysis of EDA stats (missing values, balance).")
    critique: str = Field(..., description="Technical analysis of the previous run.")
    suggestions: List[str] = Field(..., description="Actionable steps.")
    is_perfect: bool = Field(False)


class IterationRecord(BaseModel):
    iteration: int
    accuracy: float
    code: str
    stdout: str
    feedback: str


class FlowState(BaseModel):
    history: List[IterationRecord] = []
    last_feedback: str = ""


class ML_Optimization_Flow(Flow[FlowState]):

    @start()
    def validate_environment(self):
        print("--- [1] ENVIRONMENT CHECK ---")

        dataset_path = os.path.join(HOST_DATA_PATH, "tricky_data.csv")

        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset NOT found at {dataset_path}!")

        print(f"Environment ready. Dataset: {dataset_path}")
        return dataset_path

    def _get_judge_agent(self) -> Agent:
        return Agent(
            llm=llm_32b,
            role="Lead Data Scientist",
            goal="Evaluate model performance and code quality.",
            backstory=(
                "You ensure ML experiments follow best practices. "
                "You ALWAYS respond with plain text JSON only. "
                "Never use 'final_answer' as a tool."
            ),
            verbose=True,
            max_iter=5,
            cache=False,
        )

    @listen(validate_environment)
    def optimization_loop(self):

        full_data_path = os.path.join(HOST_DATA_PATH, "tricky_data.csv")
        judge = self._get_judge_agent()

        df = pd.read_csv(full_data_path)
        target_col = df.columns[-1]
        eda_summary = (
            f"Dataset Shape: {df.shape}\n"
            f"Features: {list(df.columns[:-1])}\n"
            f"Target Column: '{target_col}'\n"
            f"Missing Values:\n{df.isnull().sum().to_string()}\n"
            f"Class Balance:\n{df[target_col].value_counts().to_string()}\n\n"
            f"Data Description (Statistics):\n{df.describe().to_string()}"
        )

        coder_system = (
            "IMPORTANT: Your code MUST start with import warnings; warnings.filterwarnings('ignore').\n"
            "You are a Senior ML Engineer expert in Scikit-Learn and Pandas.\n"
            "When asked to write ML code, respond with ONLY a Python code block wrapped in ```python ... ```.\n"
            "CRITICAL: Inside the python block, BEFORE writing the pipeline, write a few lines of comments (#) "
            "explaining HOW you are using the provided EDA summary (missing values, class balance) to design the pipeline."
        )

        for i in range(5):

            print(f"\n>>> ITERATION {i + 1}")

            user_prompt = (
                f"Task: Load the dataset from '{full_data_path}' and train a classifier.\n\n"
                f"--- DATASET CONTEXT (EDA) ---\n"
                f"{eda_summary}\n"
                f"-----------------------------\n\n"
                "1. STRICT REQUIREMENT: Split the data into training and testing sets using `train_test_split` FIRST.\n"
                "2. YOU MUST build an `imblearn.pipeline.Pipeline`. The pipeline MUST include feature scaling and class balancing before the classifier.\n"
                "3. EDA MANDATORY USAGE: Look at the EDA below. If there are missing values, you MUST include an Imputer."
                "- CRITICAL RULE FOR CLASS BALANCE: Treat the dataset as PERFECTLY BALANCED if the ratio is between 50:50 and 60:40.\n"
                "- ONLY apply IF the minority class is LESS THAN 40% of the total samples. Do not guess, use the EDA stats!\n"
                "4. Evaluate the final model ONLY on the unseen testing set and print metrics clearly.\n"
                "5. IMPORTANT: Final output must include 'METRIC_ACCURACY: 0.XXXX'.\n"
                "6. ANTI-TIMEOUT RULES (MANDATORY):\n"
                "   - Use `RandomizedSearchCV` with max `n_iter=30` and `cv=3`.\n"
                "   - Max iterations/estimators <= 100.\n"
                "   - ALWAYS use `n_jobs=2`.\n"
                "   - DO NOT use GridSearchCV."
                f"\n--- DATASET CONTEXT (EDA) ---\n"
                f"{eda_summary}\n"
                f"-----------------------------\n"
            )

            

            if self.state.last_feedback:
                user_prompt += (
                    f"\nApply this feedback from the previous run:\n{self.state.last_feedback}\n"
                )

            

            messages = [
                {"role": "system", "content": coder_system},
                {"role": "user", "content": user_prompt},
            ]

            print(" [Coder] Generating code (temperature=0.2)...")
            llm_response = call_llm(messages, temperature=0.2)
            code = extract_code(llm_response)
            print(f" [Coder] Code extracted ({len(code)} chars)")

            print(" [Executor] Running code...")
            stdout = execute_python(code)
            print(f" [Executor] Output:\n{stdout}")

            acc_matches = re.findall(r"METRIC_ACCURACY:\s*(\d+\.\d+)", stdout)
            current_acc = float(acc_matches[-1]) if acc_matches else 0.0
            print(f" => Accuracy: {current_acc:.4f}")

            history_str = "\n".join([f"Iter {h.iteration}: Acc = {h.accuracy:.4f}" for h in self.state.history])
            if not history_str:
                history_str = "This is the first iteration. No history yet."

            task_review = Task(
                description=(
                    f"Review this ML run.\n"
                    f"Test Set Accuracy: {current_acc:.4f}\n\n"
                    f"--- DATASET EDA ---\n{eda_summary}\n\n"
                    f"--- CODE WRITTEN BY ENGINEER ---\n"
                    f"```python\n{code}\n```\n\n"
                    f"--- EXECUTION STDOUT ---\n"
                    f"{stdout}\n\n"
                    f"--- PAST ITERATIONS HISTORY ---\n"
                    f"{history_str}\n\n"
                    "CRITICAL INSTRUCTION: Analyze the code and STDOUT. "
                    "Look at the PAST ITERATIONS HISTORY. If the accuracy is not improving, YOUR PREVIOUS STRATEGY FAILED. "
                    "You MUST suggest a COMPLETELY NEW approach. Stop suggesting to 'refine the parameter grid' if it's clearly not working. "
                    "Instead, you MUST suggest specific Feature Engineering or Dimensionality Reduction steps inside the Pipeline. Deduce the BEST technique strictly based on the EDA summary (e.g., variance, class balance, missing values). DO NOT use basic generic examples, invent a custom preprocessing strategy."
                    "MANDATORY CONSTRAINTS THE CODER MUST FOLLOW: "
                    "- RandomizedSearchCV max n_iter=30, cv=3.\n"
                    "- Max iterations/estimators <= 100.\n"
                    "- DO NOT suggest GridSearchCV.\n\n"
                    "Respond ONLY with a JSON object with keys:\n"
                    '  "critique": string (analysis of why it failed, explicitly acknowledging past failed attempts)\n'
                    '  "suggestions": list of strings (exact technical steps and new algorithms to try)\n'
                    '  "is_perfect": boolean\n'
                ),
                expected_output="Raw JSON object.",
                agent=judge,
                output_pydantic=JudgeOutput,
            )

            res_review = Crew(
                agents=[judge],
                tasks=[task_review],
                cache=False,
            ).kickoff()

            try:
                review_data = res_review.pydantic
            except Exception:
                review_data = None

            if review_data is None:
                review_data = JudgeOutput(
                    critique="Could not parse judge output.",
                    suggestions=["Retry with a different approach."],
                    is_perfect=False,
                )

            self.state.history.append(
                IterationRecord(
                    iteration=i + 1,
                    accuracy=current_acc,
                    code=code,
                    stdout=stdout,
                    feedback=review_data.critique,
                )
            )

            self.state.last_feedback = (
                f"Critique: {review_data.critique}. "
                f"Suggestions: {'; '.join(review_data.suggestions)}"
            )

            print(f" => Judge is_perfect: {review_data.is_perfect}")

            if current_acc > 0.75 or review_data.is_perfect:
                print(" => Stopping early: satisfactory result.")
                break

    @listen(optimization_loop)
    def save_results(self):

        try:
            records = [h.model_dump() for h in self.state.history]
        except AttributeError:
            records = [h.dict() for h in self.state.history]

        df = pd.DataFrame(records)

        df.drop(columns=["code", "stdout"], errors="ignore").to_excel(
            "server_optimization2.xlsx",
            index=False,
        )

        with open("server_optimization2.txt", "w") as f:
            for r in self.state.history:
                f.write(f"=== ITERATION {r.iteration} | accuracy={r.accuracy:.4f} ===\n")
                f.write(f"--- CODE ---\n{r.code}\n")
                f.write(f"--- STDOUT ---\n{r.stdout}\n")
                f.write(f"--- FEEDBACK ---\n{r.feedback}\n\n")

        print("Results saved.")
        print(df[["iteration", "accuracy", "feedback"]].to_string(index=False))


if __name__ == "__main__":
    ML_Optimization_Flow().kickoff()
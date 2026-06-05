"""OpenAI Agent for solving 1D ARC tasks using Chain-of-Thought prompting."""

import json
from typing import List, Dict, Any
from openai import OpenAI


class OpenAIAgent:
    """Agent that uses OpenAI API to solve 1D ARC tasks with CoT reasoning."""
    
    def __init__(self, api_key: str, model: str = "gpt-4o-mini", temperature: float = 0.0, max_tokens: int = 2000):
        """
        Initialize the OpenAI agent.
        
        Args:
            api_key: OpenAI API key
            model: Model name to use
            temperature: Temperature for sampling
            max_tokens: Maximum tokens in response
        """
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def create_cot_prompt(self, train_examples: List[Dict[str, Any]], test_input: List[List[int]]) -> str:
        """
        Create a Chain-of-Thought prompt with few-shot examples.
        
        Args:
            train_examples: List of training examples with input/output
            test_input: The test input to solve
            
        Returns:
            Formatted prompt string
        """
        prompt = """You are solving a 1D pattern recognition task. Given input-output examples, you need to identify the transformation rule and apply it to a new test case.

Let's think through this step by step using Chain-of-Thought reasoning.

"""
        
        # Add training examples
        for i, example in enumerate(train_examples, 1):
            input_seq = example['input'][0]
            output_seq = example['output'][0]
            prompt += f"Example {i}:\n"
            prompt += f"Input:  {input_seq}\n"
            prompt += f"Output: {output_seq}\n\n"
        
        # Add reasoning instruction
        prompt += """Now, let's analyze the pattern:

1. First, carefully observe what changes between input and output in each example
2. Identify the common transformation rule across all examples
3. Think step-by-step about the logic behind the transformation
4. Apply this rule to the test case

Analysis and Reasoning:
[Think through the pattern step by step]

Based on the pattern, the transformation rule is:
[State the rule clearly]

Now apply this rule to the test case:
"""
        
        # Add test input
        test_seq = test_input[0]
        prompt += f"\nTest Input: {test_seq}\n\n"
        prompt += """Think through step-by-step how to apply the rule, then provide your final answer.

Final Answer (provide ONLY the output array in Python list format, e.g., [0, 1, 2, 3]):
"""
        
        return prompt
    
    def parse_response(self, response_text: str) -> List[int]:
        """
        Parse the model's response to extract the predicted output array.
        
        Args:
            response_text: Raw response from the model
            
        Returns:
            Predicted output as a list of integers
        """
        # Look for list-like patterns in the response
        lines = response_text.strip().split('\n')
        
        # Try to find and parse the last array in the response
        for line in reversed(lines):
            line = line.strip()
            if line.startswith('[') and line.endswith(']'):
                try:
                    # Clean up the line and parse it
                    result = json.loads(line)
                    if isinstance(result, list) and all(isinstance(x, int) for x in result):
                        return result
                except json.JSONDecodeError:
                    continue
        
        # If no valid array found, try to extract from markdown code blocks
        if '```' in response_text:
            parts = response_text.split('```')
            for part in parts:
                part = part.strip()
                if part.startswith('python'):
                    part = part[6:].strip()
                if part.startswith('[') and ']' in part:
                    try:
                        # Extract just the array part
                        array_str = part[part.index('['):part.index(']')+1]
                        result = json.loads(array_str)
                        if isinstance(result, list) and all(isinstance(x, int) for x in result):
                            return result
                    except (json.JSONDecodeError, ValueError):
                        continue
        
        raise ValueError(f"Could not parse valid array from response: {response_text[:200]}...")
    
    def solve_task(self, train_examples: List[Dict[str, Any]], test_input: List[List[int]]) -> Dict[str, Any]:
        """
        Solve a 1D ARC task using the agent.
        
        Args:
            train_examples: List of training examples
            test_input: Test input to solve
            
        Returns:
            Dictionary containing prediction, reasoning, and metadata
        """
        # Create the prompt
        prompt = self.create_cot_prompt(train_examples, test_input)
        
        # Call OpenAI API
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert at pattern recognition and logical reasoning. You excel at analyzing examples to discover underlying transformation rules."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            response_text = response.choices[0].message.content
            
            # Parse the response to get the prediction
            prediction = self.parse_response(response_text)
            
            return {
                "prediction": [prediction],  # Wrap in list to match expected format
                "reasoning": response_text,
                "success": True,
                "error": None,
                "prompt": prompt,
                "model": self.model,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }
            }
        
        except Exception as e:
            return {
                "prediction": None,
                "reasoning": None,
                "success": False,
                "error": str(e),
                "prompt": prompt,
                "model": self.model,
                "usage": None
            }


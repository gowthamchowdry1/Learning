# Python Theoretical — Part 1: Core Python Basics

*Source: Pages 4–7*

## 1. Modules

* **Analogy:** A toolbox. Instead of carrying every tool ever made, you grab the specific toolbox (e.g., the woodworking toolbox) you need for the job.

```python
# Save this in a file named helper.py
def greet(name):
    return f"Hello, {name}!"

# In your main file, import and use it
import helper
print(helper.greet("Alice"))
# Output: Hello, Alice
```

## 2. Counter (`collections.Counter`)

* **Analogy:** A tally sheet. You give it a pile of items, and it automatically counts how many of each item you have.

```python
from collections import Counter

fruits = ["apple", "banana", "apple", "orange", "banana", "apple"]
fruit_counts = Counter(fruits)
print(fruit_counts)
# Output: Counter({'apple': 3, 'banana': 2, 'orange': 1})

# Another Method without Counter
fruits_count = {}
for i in fruits:
    if i in fruits_count:
        fruits_count[i] = fruits_count[i] + 1
    else:
        fruits_count[i] = 1
print(fruits_count)
# Output: {'apple': 3, 'banana': 2, 'orange': 1}
```

## 3. Basic Data Types

* **Analogy:** Different shaped containers in your kitchen. You don't put soup in a colander, and you don't put dry flour in a mesh bag.
  * **Numeric:** Numbers (integers or decimals).
  * **Text (String):** Standard written words wrapped in quotes.
  * **Sequence (List/Tuple):** An ordered lineup of items.
  * **Mapping (Dictionary):** A key linked directly to its value/definition.
  * **Boolean:** A simple light switch—either `True` (On) or `False` (Off).
  * **Binary:** Raw computer data (`0`s and `1`s) used for files or images.

## 4. Comprehensions

* **Analogy:** A factory assembly line conveyor belt. You feed it raw materials, it processes them instantly, and drops the finished products into a new box.

```python
numbers = [1, 2, 3, 4]

# Method 1: Traditional loop
res = []
for i in numbers:
    res.append(i * i)
print(res)

# Method 2: List Comprehension
squares = [x * x for x in numbers]
print(squares)
# Output: [1, 4, 9, 16]
```

## 5. Date & Time

* **Analogy:** A digital watch and calendar inside your code that keeps track of the current moment or handles scheduling.

```python
from datetime import datetime

now = datetime.now()
print("Current time:", now)
print("Formatted Date:", now.strftime("%Y-%m-%d"))
```

## 6. Control Flow (`if-else`, `for`, `while`)

* **Analogy:** Driving a car. `if-else` is choosing to turn left or right based on a road sign. A `for` loop is driving past 5 specific traffic lights. A `while` loop is driving in circles until your gas tank runs empty.

```python
# If-Else
score = 85
if score >= 50:
    print("Pass")
else:
    print("Fail")

# For loop (runs a set number of times)
for i in range(3):
    print(f"Loop iteration {i}")

# While loop (runs until a condition changes)
a = 3
while a > 0:
    print(a)
    a -= 1
# Output: 3, 2, 1
```

## 7. User Defined Functions (UDF) & Lambda

* **Analogy:** A recipe. A standard UDF is a recipe printed in a cookbook with a name. A Lambda function is a quick recipe scribbled on a sticky note that you use once and throw away.

```python
# Standard UDF
def add_five(x):
    return x + 5

# Lambda Function (Anonymous, single-line)
quick_add_five = lambda x: x + 5

print(add_five(10))        # 15
print(quick_add_five(10))  # 15
```

## 8. List `[item1, item2]`

A list is an ordered, modifiable (mutable) sequence of items. It acts like a dynamic array where you can freely add, remove, or rearrange items.

* **When to use:** When you have a collection of items where sequence matters and you need to update or modify items frequently (e.g., a shopping cart or user names).
* **Common commands:** `append`, `extend`, `pop`, `remove`, `sort`, `reverse`, `copy`, `insert`, `clear`, `del`, `count`, `index`.

```python
# Adding Elements
nums = [1, 2, 4]
nums.insert(2, 3)  # nums becomes [1, 2, 3, 4]

a = [1, 2]
b = a + [3, 4]     # b is [1, 2, 3, 4]

# Removing Elements
# pop(index=-1): Removes and returns element at index (default: last item)
# remove(element): Removes first matching value; raises ValueError if missing
# clear(): Empties the list (length 0)
# del nums[0]: Deletes item at index or slice

# Searching and Ordering
letters = ['a', 'b', 'c']
letters.index('b')   # Returns 1

nums = [1, 2, 2, 3]
nums.count(2)        # Returns 2

nums = [3, 1, 4]
nums.sort()          # In-place sort -> [1, 3, 4]
nums.reverse()       # In-place reverse -> [4, 3, 1]

original = [1, 2, 3]
new_clone = original.copy()  # Shallow copy (equivalent to original[:])
```

## 9. Tuple `(item1, item2)`

A tuple is identical to a list, except it is **immutable** (cannot be changed after creation).

* **When to use:** For read-only data structures that must remain constant (e.g., coordinates $(x, y)$ or database records). Because they are unchangeable, they are faster than lists and can be used as dictionary keys.
* **Commands:** `count(value)`, `index(value)`.

```python
geographic_coordinates = (40.7128, -74.0060)
print(geographic_coordinates)  # (40.7128, -74.006)
```

## 10. Set `{item1, item2}`

A set is an unordered collection of entirely unique items. It automatically strips away duplicate values and does not support index-based lookup.

* **When to use:** Deduplicating items, fast membership checks, or mathematical set operations (`union`, `intersection`, `difference`).
* **Commands:** `add`, `update`, `remove`, `discard`, `pop`, `clear`, `union`, `intersection`, `difference`.

```python
unique_ids = set([1, 2, 2, 3])
print(unique_ids)  # {1, 2, 3}

set_a = {1, 2, 3, 4}
set_b = {3, 4, 5, 6}
print("Union:", set_a.union(set_b))                # {1, 2, 3, 4, 5, 6}
print("Intersection:", set_a.intersection(set_b))  # {3, 4}
```

## 11. Dictionary `{"key": "value"}`

A dictionary stores data in key-value pairs for fast key-based retrieval.

* **Commands:** `keys()`, `values()`, `items()`, `get(key, default=None)`, `update()`.

```python
user = {'name': 'Alice', 'age': 25, 'city': 'Chennai'}

for key in user.keys():
    print("Key:", key)

for value in user.values():
    print("Value:", value)

for key, value in user.items():
    print(f"Pair -> {key}: {value}")

# Updating multiple values
new_data = {'country': 'India', 'verified': True}
user.update(new_data)
```

## 12. Map, Filter, Reduce

* **Analogy:** Managing a team. `map` tells everyone to double their output. `filter` keeps only those who met their goal. `reduce` combines everyone's numbers into one final total.

```python
from functools import reduce

numbers = [1, 2, 3, 4]

# Map: Multiply every element by 2
doubled = list(map(lambda x: x * 2, numbers))          # [2, 4, 6, 8]

# Filter: Keep only even numbers
evens = list(filter(lambda x: x % 2 == 0, numbers))    # [2, 4]

# Reduce: Combine all elements into one value
total_sum = reduce(lambda x, y: x + y, numbers)        # 10
```

## 13. File Handling

* **Analogy:** Opening a filing cabinet, reading or writing a document, and closing the drawer securely using `with` so resources are automatically released.

```python
# Writing to a file
with open("test.txt", "w") as file:
    file.write("Hello World from Python!")

# Reading from a file
with open("test.txt", "r") as file:
    content = file.read()
    print(content)
```

---

# Python Theoretical — Part 2: Advanced Python Concepts

*Source: Pages 7–9*

## 14. Magic Methods (Dunder Methods)

* **Analogy:** Behind-the-scenes puppet strings that customize how Python's built-in operations (`print()`, `+`, `len()`) behave on custom objects.

```python
class Book:
    def __init__(self, title):
        self.title = title

    def __str__(self):
        return f"Book Title: {self.title}"

my_book = Book("Python Basics")
print(my_book)  # Output: Book Title: Python Basics
```

## 15. Enumerate

* **Analogy:** A race tracker that calls out both the runner's position index and their name at the same time.

```python
fruits = ["apple", "banana", "cherry"]
for index, fruit in enumerate(fruits):
    print(f"Index {index}: {fruit}")
```

## 16. Decorators

* **Analogy:** Gift wrapping. You wrap an existing function with extra logic that runs before and/or after the original function executes.

```python
def my_decorator(func):
    def wrapper():
        print("Something is happening BEFORE the function runs.")
        func()
        print("Something is happening AFTER the function runs.")
    return wrapper

@my_decorator
def say_hello():
    print("Hello!")

say_hello()
```

## 17 & 18. Generators vs. Functions (Memory Savings)

* **Analogy:** A standard function buys a whole box of 100 donuts at once (occupying RAM immediately). A generator presses out one fresh donut at a time only when requested via `next()`.
* **Why it matters:** Generating `1` to `10,000,000` in a list allocates all 10 million integers in RAM at once, whereas a generator holds only the current value in memory.

```python
# Standard Function
def normal_function():
    return [1, 2, 3]

# Generator Function
def generator_function():
    yield 1
    yield 2
    yield 3

gen = generator_function()
print(next(gen))  # 1
print(next(gen))  # 2
```

## 19. Arrays vs. Lists

* **Analogy:** A Python `list` is a shopping cart holding mixed types; an `array.array` is an egg carton holding elements of a single uniform C type (`'i'` for integers).

```python
import array

my_list = [1, "apple", True]
my_array = array.array('i', [1, 2, 3, 4])
```

## 20. `*args` and `**kwargs`

* **Analogy:** An "All You Can Eat" pass. `*args` captures unlimited unnamed positional arguments as a `tuple`; `**kwargs` captures unlimited named keyword arguments as a `dict`.

```python
def multi_printer(*args, **kwargs):
    print("Args (ordered items):", args)
    print("Kwargs (named items):", kwargs)

multi_printer("apple", "banana", price=1.99, store="Market")
# Args: ('apple', 'banana')
# Kwargs: {'price': 1.99, 'store': 'Market'}

def add_all_prices(*args):
    return sum(args)

def make_profile(name, age, **kwargs):
    print(f"User: {name}, Age: {age}")
    print(f"Extra Info: {kwargs}")
```

## 21. Object-Oriented Programming (OOP)

* **Analogy:** Blueprints and Buildings. A `class` is the blueprint; an `object` is the physical house built from it; **Inheritance** extends a base blueprint; **Polymorphism** overrides methods for specialized behavior.

```python
class Animal:
    def __init__(self, name):
        self.name = name

    def speak(self):
        return "Generic Sound"

class Dog(Animal):
    def speak(self):  # Method overriding (Polymorphism)
        return "Woof!"

my_dog = Dog("Buddy")
print(my_dog.name)     # Buddy
print(my_dog.speak())  # Woof!
```

## 22. Environment Variables

* **Analogy:** A secure sticky note outside your source code holding sensitive credentials so secrets are never hard-coded.

```python
import os

os.environ["DATABASE_PASSWORD"] = "SuperSecret123"
pass_key = os.getenv("DATABASE_PASSWORD")
print("Password accessed securely:", pass_key)
```

## 23. Shallow Copy vs. Deep Copy

* **Analogy:** A shallow copy duplicates only the outer container (nested mutable lists still point to the same inner objects); a deep copy recursively duplicates all nested objects so both copies are 100% independent.

```python
import copy

original = [[1, 2], [3, 4]]
shallow = copy.copy(original)
deep = copy.deepcopy(original)

original[0][0] = 99
print("Shallow:", shallow)  # [[99, 2], [3, 4]] (Affected!)
print("Deep:", deep)        # [[1, 2], [3, 4]] (Safe!)
```

---

# Python Theoretical — Part 3: DataFrames, Concurrency & Exceptions

*Source: Pages 9–12*

## 24. Pandas DataFrame Operations

* **Analogy:** A programmable spreadsheet table controlled via Python code.

```python
import pandas as pd
import numpy as np

# 1. Create DataFrame
data = {'Name': ['Alice', 'Bob', None], 'Age': [25, np.nan, 30]}
df = pd.DataFrame(data)

# 2. Handle missing values
df['Age'] = df['Age'].fillna(0)
df = df.dropna()

# 3. Update columns
df['Age'] = df['Age'] + 1

# 4. Selection: .loc uses labels; .iloc uses integer positions
print(df.loc[0, 'Name'])   # "Alice"
print(df.iloc[0, 0])       # "Alice"
```

## 25. Garbage Collection & Memory Management

* **Analogy:** A cleaning crew that frees memory once objects no longer have active references.

```python
import gc

x = [1, 2, 3]
del x          # Removes reference
gc.collect()   # Triggers garbage collection manually
```

## 26. Multi-Threading vs. Multi-Processing & The GIL

* **The GIL (Global Interpreter Lock):** A mutex in CPython allowing only one thread to execute Python bytecode at a time per process.

| Feature | Multi-Threading | Multi-Processing |
| :--- | :--- | :--- |
| **Best For** | I/O-bound tasks (web scraping, API calls, file downloads) | CPU-bound tasks (ML training, image processing, heavy math) |
| **Memory** | Shared memory space across threads | Isolated independent memory space per process |
| **GIL Status** | Restricted by the GIL | Bypassed (each process has its own Python interpreter) |
| **Crash Impact** | Thread crash can take down the whole process | Other processes continue running independently |
| **Overhead** | Lightweight (low RAM/CPU startup cost) | Heavy (higher memory and process spawn overhead) |

```python
import threading
import multiprocessing

def worker_task():
    print("Task executed.")

thread = threading.Thread(target=worker_task)
thread.start()

process = multiprocessing.Process(target=worker_task)
process.start()
```

## 27. Caching (`@lru_cache`)

* **Analogy:** Writing down the answer to an expensive calculation on a notepad so repeated calls with the same input return instantly.

```python
from functools import lru_cache

@lru_cache(maxsize=32)
def heavy_calculation(n):
    return n * n

print(heavy_calculation(4))  # Computes result
print(heavy_calculation(4))  # Instant cache hit
```

## 28. Special Attributes (`__init__`, `__name__ == "__main__"`)

* `__init__`: Constructor method called automatically when instantiating a class.
* `if __name__ == "__main__":`: Ensures code runs only when executed directly as the main script, not when imported as a module.

## 29. Getters and Setters (`@property`)

* **Analogy:** A security guard validating values before letting anyone modify an internal attribute.

```python
class Thermostat:
    def __init__(self, temp):
        self._temp = temp

    @property
    def temp(self):
        return self._temp

    @temp.setter
    def temp(self, val):
        if 0 <= val <= 100:
            self._temp = val
        else:
            raise ValueError("Invalid temperature!")

t = Thermostat(22)
t.temp = 25
```

## 30. Exception Handling & Traceback

* **Analogy:** A safety net (`try`/`except`) with a `finally` cleanup crew that always runs.

| Handling Style | Syntax Pattern | Best Used For |
| :--- | :--- | :--- |
| **Specific** | `except ZeroDivisionError:` | Targeting precise, anticipated failure points |
| **Grouped** | `except (ValueError, TypeError):` | Shared recovery logic for multiple error types |
| **Sequential** | Multiple `except` blocks | Distinct recovery steps per error type |
| **Comprehensive** | `try ... except ... else ... finally` | Isolating normal logic, errors, success path, and cleanup |
| **Manual** | `raise ValueError("msg")` | Enforcing custom validation rules |

```python
import traceback

try:
    result = 10 / 0
except ZeroDivisionError:
    print("Caught an error smoothly!")
    traceback.print_exc()
else:
    print("Runs only if try block succeeded with no exceptions.")
finally:
    print("Always runs for resource cleanup.")
```

---

# Python Theoretical — Parts 4 & 5: Algorithms & Interview Scenarios

*Source: Pages 12–13*

## 31. HashMap (Python Dictionaries)

* Provides average $O(1)$ lookup time using hash tables.

```python
hash_map = {"ID_104": "John Doe", "ID_105": "Jane Smith"}
print(hash_map["ID_104"])
```

## 32. Binary Search

* Repeatedly halves a sorted list to find a target in $O(\log n)$ time.

```python
def binary_search(sorted_list, target):
    low = 0
    high = len(sorted_list) - 1
    while low <= high:
        mid = (low + high) // 2
        if sorted_list[mid] == target:
            return mid
        elif sorted_list[mid] < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1
```

## 33. Breadth-First Search (BFS)

* Explores graph nodes layer by layer using a FIFO queue (`collections.deque`).

```python
from collections import deque

def bfs(graph, start_node):
    visited = set([start_node])
    queue = deque([start_node])
    while queue:
        node = queue.popleft()
        print(node, end=" ")
        for neighbor in graph[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
```

## 34. Palindrome Check

```python
def is_palindrome(text):
    clean_text = text.lower()
    return clean_text == clean_text[::-1]

print(is_palindrome("Racecar"))  # True
```

## 35. JSON Serialization (`json.dumps` vs. `json.loads`)

* `json.dumps(obj)`: Serializes a Python object into a JSON-formatted string.
* `json.loads(str)`: Parses a JSON-formatted string back into a Python object.

```python
import json

data_dict = {"name": "Bob", "age": 30}
json_string = json.dumps(data_dict)
parsed_dict = json.loads(json_string)
```

## 36. Debugging Memory Issues in a Python Job

1. **Profile Memory Consumption:** Use `memory_profiler` or Python's built-in `tracemalloc` module to take memory snapshots across execution steps.
2. **Find the Culprit:** Look for global lists, caches, or objects accumulating references inside loops without being cleared.
3. **Fix Strategies:**
   * Replace large in-memory lists with **Generators** to stream rows lazily.
   * Delete unused large objects (`del`) and process datasets in bounded chunks.

## 37. Optimizing String Concatenation Performance

```python
# BAD PATH: O(n^2) string copying inside loops
def slow_concatenation(list_of_strings):
    result = ""
    for s in list_of_strings:
        result += s + " "
    return result

# GOOD PATH: Linear-time C-optimized join
def fast_concatenation(list_of_strings):
    return " ".join(list_of_strings)
```

## 38. Reading Large Datasets Without Failure

* **Process in chunks:** Use `chunksize` in `pd.read_csv()` or stream line-by-line.
* **Optimize data types:** Downcast numerics (`int64` $\rightarrow$ `int32`) and convert repetitive strings to `category` (can cut RAM by up to 80%).
* **Filter columns at intake:** Pass `usecols=[...]` to load only required columns.
* **Use out-of-core / distributed engines:** Use **Polars**, **Dask**, or **PySpark** for lazy execution beyond single-machine RAM.
* **Use columnar binary formats:** Store data as **Parquet** or **Feather** instead of raw CSV/JSON.
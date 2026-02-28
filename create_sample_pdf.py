"""
create_sample_pdf.py
--------------------
Generates a sample placement preparation PDF in the data/ folder.

Run once to create a demo PDF so you can test the system without your own files:
    python create_sample_pdf.py

Requires:
    pip install reportlab
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.enums import TA_LEFT

OUTPUT_PATH = os.path.join("data", "sample.pdf")

CONTENT = [
    ("Placement Preparation Guide", "h1"),
    ("1. Data Structures & Algorithms", "h2"),
    ("""Arrays are contiguous memory locations used to store elements of the same type.
Common operations: traversal O(n), insertion O(n), deletion O(n), access O(1).
Key problems: Two Sum, Maximum Subarray (Kadane's Algorithm), Rotate Array.""", "body"),
    ("""Linked Lists consist of nodes where each node contains data and a pointer to the next node.
Types: Singly, Doubly, Circular. Key operations: insert at head O(1), search O(n).
Common interview questions: Reverse a linked list, Detect cycle (Floyd's algorithm),
Find middle element, Merge two sorted lists.""", "body"),
    ("""Binary Trees: each node has at most two children.
Traversals: Inorder (Left-Root-Right), Preorder (Root-Left-Right), Postorder (Left-Right-Root).
Binary Search Tree (BST): left < root < right, search O(log n) average.
Common problems: Height of tree, Level-order traversal (BFS), Lowest Common Ancestor.""", "body"),
    ("""Dynamic Programming (DP): solve complex problems by breaking them into overlapping subproblems.
Key concepts: Memoization (top-down), Tabulation (bottom-up).
Classic DP problems:
- Fibonacci sequence
- 0/1 Knapsack problem
- Longest Common Subsequence (LCS)
- Longest Increasing Subsequence (LIS)
- Coin Change problem
- Matrix Chain Multiplication""", "body"),
    ("""Sorting Algorithms comparison:
- Bubble Sort: O(n^2) — simple but inefficient
- Merge Sort: O(n log n) — stable, divide and conquer
- Quick Sort: O(n log n) average, O(n^2) worst — in-place
- Heap Sort: O(n log n) — uses binary heap
- Counting Sort: O(n+k) — for integers in a known range""", "body"),
    ("2. Object-Oriented Programming (OOP)", "h2"),
    ("""The four pillars of OOP:
1. Encapsulation — bundling data and methods, restricting direct access using access modifiers.
2. Abstraction — hiding implementation details, exposing only essential features.
3. Inheritance — a class (child) derives properties from another class (parent). Promotes code reuse.
4. Polymorphism — one interface, many implementations. Compile-time (overloading) and Runtime (overriding).""", "body"),
    ("""Key OOP concepts for interviews:
- Abstract class vs Interface: abstract class can have concrete methods; interface (in Java) cannot (before Java 8).
- Constructor: special method called at object creation. No return type.
- 'this' keyword: refers to the current object instance.
- 'super' keyword: refers to the parent class.
- Static vs Instance methods: static belongs to class, instance belongs to object.""", "body"),
    ("3. Database Management (SQL)", "h2"),
    ("""SQL Basics:
- DDL: CREATE, ALTER, DROP, TRUNCATE
- DML: SELECT, INSERT, UPDATE, DELETE
- DCL: GRANT, REVOKE
- TCL: COMMIT, ROLLBACK, SAVEPOINT

Key Clauses: WHERE, GROUP BY, HAVING, ORDER BY, LIMIT
Joins: INNER JOIN, LEFT JOIN, RIGHT JOIN, FULL OUTER JOIN, SELF JOIN, CROSS JOIN""", "body"),
    ("""Normalization eliminates redundancy and ensures data integrity.
1NF: Atomic values, no repeating groups.
2NF: 1NF + no partial dependency on composite primary key.
3NF: 2NF + no transitive dependency.
BCNF: Every determinant must be a candidate key.

Indexes improve query performance. Types: B-Tree, Hash, Full-text.
ACID properties: Atomicity, Consistency, Isolation, Durability.""", "body"),
    ("4. Computer Networks", "h2"),
    ("""OSI Model (7 layers):
7. Application (HTTP, FTP, SMTP)
6. Presentation (encryption, compression)
5. Session (session management)
4. Transport (TCP, UDP)
3. Network (IP, routing)
2. Data Link (MAC address, switches)
1. Physical (cables, signals)

TCP vs UDP: TCP is connection-oriented, reliable, ordered. UDP is connectionless, faster, no guarantee.""", "body"),
    ("""HTTP Methods: GET (retrieve), POST (create), PUT (update/replace), PATCH (partial update), DELETE.
HTTP Status Codes: 200 OK, 201 Created, 400 Bad Request, 401 Unauthorized, 403 Forbidden,
404 Not Found, 500 Internal Server Error.

DNS (Domain Name System): translates domain names to IP addresses.
IP Addressing: IPv4 (32-bit), IPv6 (128-bit). Subnetting divides networks into smaller segments.""", "body"),
    ("5. HR Interview Questions", "h2"),
    ("""Tell me about yourself:
Structure: Present → Past → Future.
Example: "I am a final-year Computer Science student at XYZ University with a CGPA of 8.5.
I have interned at ABC Corp where I developed REST APIs using Python and Django.
I am passionate about backend development and looking to join a team where I can contribute
to scalable software solutions." """, "body"),
    ("""Why do you want to join our company?
Research the company: products, culture, recent news, tech stack.
Example: "I have always admired [Company]'s commitment to innovation, especially [specific product].
The engineering culture of writing clean, tested code aligns with my values.
I believe this role will allow me to grow as an engineer while contributing to meaningful projects." """, "body"),
    ("""Strengths and Weaknesses:
Strength example: "I am a quick learner — I picked up React.js in two weeks during my internship
and delivered the feature on time."
Weakness example: "I tend to over-engineer solutions. I've been working on this by setting time-boxes
for design decisions and shipping MVPs faster." """, "body"),
    ("""Where do you see yourself in 5 years?
"I see myself as a senior software engineer, having mastered distributed systems and cloud architecture.
I hope to mentor junior developers and lead technical decisions on impactful projects." """, "body"),
    ("6. Aptitude Quick Reference", "h2"),
    ("""Speed, Time & Distance: Distance = Speed × Time
If A and B travel towards each other, relative speed = Speed_A + Speed_B.
If in same direction, relative speed = |Speed_A - Speed_B|.

Percentage: (Part / Whole) × 100
Percentage increase = (Increase / Original) × 100
Percentage decrease = (Decrease / Original) × 100

Profit & Loss: Profit = SP - CP, Loss = CP - SP
Profit% = (Profit / CP) × 100""", "body"),
    ("""Probability: P(Event) = Favourable outcomes / Total outcomes
P(A ∪ B) = P(A) + P(B) - P(A ∩ B)
P(A') = 1 - P(A)

Permutation: nPr = n! / (n-r)!  — order matters
Combination: nCr = n! / (r! × (n-r)!)  — order does not matter

Average = Sum of all values / Number of values
Weighted Average = Σ(weight × value) / Σ(weights)""", "body"),
]

STYLES = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=STYLES["Heading1"], spaceAfter=12)
H2 = ParagraphStyle("H2", parent=STYLES["Heading2"], spaceBefore=16, spaceAfter=8)
BODY = ParagraphStyle("Body", parent=STYLES["Normal"], spaceAfter=10, leading=16)


def build_pdf(output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    story = []
    for text, style in CONTENT:
        if style == "h1":
            story.append(Paragraph(text, H1))
        elif style == "h2":
            story.append(Paragraph(text, H2))
        else:
            # Replace newlines with <br/> for ReportLab
            html_text = text.replace("\n", "<br/>")
            story.append(Paragraph(html_text, BODY))
        story.append(Spacer(1, 0.2 * cm))

    doc.build(story)
    print(f"[create_sample_pdf] ✅ Sample PDF created at: {output_path}")


if __name__ == "__main__":
    build_pdf(OUTPUT_PATH)

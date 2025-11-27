import os
import json
import pickle
import numpy as np
import random
from flask import Flask, request, render_template, jsonify, session, redirect, url_for
from sentence_transformers import SentenceTransformer, util

# ==========================================
# 0. FLASK APP INIT
# ==========================================

app = Flask(__name__)
app.secret_key = 'your_secret_key_here' 

# File to store data permanently
DB_FILE = 'quiz_db.json'

# ==========================================
# 1. DATABASE MANAGEMENT (Load/Save)
# ==========================================

# Default Data
default_db = {
    "users": {
        "admin": {"password": "admin123", "role": "admin"}
    },
    "results": []
}

def load_db():
    """Loads users and results from the JSON file."""
    if not os.path.exists(DB_FILE):
        return default_db
    try:
        with open(DB_FILE, 'r') as f:
            return json.load(f)
    except:
        return default_db

def save_db(data):
    """Saves users and results to the JSON file."""
    try:
        with open(DB_FILE, 'w') as f:
            json.dump(data, f, indent=4)
    except Exception as e:
        print(f"Error saving DB: {e}")

# Load data at startup
db_data = load_db()
users_db = db_data['users']
results_db = db_data['results']

# ==========================================
# 2. CONFIGURATION
# ==========================================

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

api_key = os.environ.get("GOOGLE_API_KEY", "")
model = None

if GENAI_AVAILABLE and api_key:
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-pro')
        print("✅ Gemini API Configured")
    except:
        model = None

# Load Models
print("⏳ Loading Models...")
try:
    dl_model = SentenceTransformer('all-MiniLM-L6-v2')
except:
    dl_model = None

try:
    import pickle
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'ml_models', 'placement_model.pkl')
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            placement_model = pickle.load(f)
    else:
        placement_model = None
except:
    placement_model = None

# ==========================================
# 3. QUESTION BANK (Fallback)
# ==========================================

PROFESSIONAL_DATA = {
    "Operating System": [
        {"id": 1, "question": "Which of the following is NOT a valid state of a thread?", "options": ["Running", "Ready", "Blocked", "Parsing"], "correct_answer": "Parsing", "explanation": "Threads have states like Running, Ready, and Blocked. Parsing is not a thread state."},
        {"id": 2, "question": "What is the main function of the command interpreter?", "options": ["To provide the interface between the API and application program", "To handle the files in the operating system", "To get and execute the next user-specified command", "None of the mentioned"], "correct_answer": "To get and execute the next user-specified command", "explanation": "The command interpreter reads commands from the user or a file and executes them."},
        {"id": 3, "question": "Banker's algorithm is used for?", "options": ["Deadlock Avoidance", "Deadlock Prevention", "Deadlock Detection", "Deadlock Recovery"], "correct_answer": "Deadlock Avoidance", "explanation": "Banker's algorithm avoids deadlock by checking safe states before allocating resources."},
        {"id": 4, "question": "Which scheduling algorithm is also called shortest-job-first?", "options": ["SJF", "Round Robin", "Priority", "FCFS"], "correct_answer": "SJF", "explanation": "SJF stands for Shortest Job First."},
        {"id": 5, "question": "In UNIX, which system call creates the new process?", "options": ["fork", "create", "new", "none of the mentioned"], "correct_answer": "fork", "explanation": "The fork() system call is used to create a new process in UNIX."},
        {"id": 6, "question": "A problem encountered in multitasking when a process is perpetually denied necessary resources is called:", "options": ["Deadlock", "Starvation", "Inversion", "Aging"], "correct_answer": "Starvation", "explanation": "Starvation occurs when low-priority processes never get CPU time."},
        {"id": 7, "question": "Which of the following is a non-preemptive scheduling algorithm?", "options": ["Round Robin", "FCFS", "SRTF", "Multilevel Queue"], "correct_answer": "FCFS", "explanation": "First-Come-First-Serve (FCFS) runs a process until it finishes or blocks."},
        {"id": 8, "question": "What is Thrashing?", "options": ["High CPU utilization", "High I/O rate", "High Paging activity", "Low Paging activity"], "correct_answer": "High Paging activity", "explanation": "Thrashing occurs when the system spends more time swapping pages than executing instructions."},
        {"id": 9, "question": "Inter-process communication (IPC) can be done using:", "options": ["Mails", "Shared Memory", "Message Passing", "All of the mentioned"], "correct_answer": "All of the mentioned", "explanation": "IPC mechanisms include shared memory, message passing, pipes, etc."},
        {"id": 10, "question": "The time taken for the disk arm to move the heads to the cylinder containing the desired sector is called:", "options": ["Seek Time", "Rotational Latency", "Transfer Time", "Access Time"], "correct_answer": "Seek Time", "explanation": "Seek time is the mechanical delay to move the disk arm."},
        {"id": 11, "question": "Which memory management technique suffers from external fragmentation?", "options": ["Paging", "Segmentation", "Swapping", "None"], "correct_answer": "Segmentation", "explanation": "Segmentation can leave small holes of unused memory (external fragmentation)."},
        {"id": 12, "question": "A semaphore is a:", "options": ["Hardware", "Integer Variable", "Function", "Thread"], "correct_answer": "Integer Variable", "explanation": "A semaphore is an integer variable used for synchronization."},
        {"id": 13, "question": "What is the size of a page table dependent on?", "options": ["Page size", "Number of frames", "Number of pages in process", "Main memory size"], "correct_answer": "Number of pages in process", "explanation": "Each page in the logical address space needs an entry in the page table."},
        {"id": 14, "question": "FIFO page replacement algorithm suffers from:", "options": ["Belady's Anomaly", "Starvation", "Deadlock", "Thrashing"], "correct_answer": "Belady's Anomaly", "explanation": "Belady's Anomaly means increasing page frames can sometimes increase page faults."},
        {"id": 15, "question": "Which of the following is NOT a type of kernel?", "options": ["Monolithic", "Micro", "Hybrid", "Nano"], "correct_answer": "Nano", "explanation": "Nano is not a standard classification of OS kernels."}
    ],
    "DSA": [
        {"id": 1, "question": "What is the time complexity of Binary Search?", "options": ["O(n)", "O(log n)", "O(n log n)", "O(1)"], "correct_answer": "O(log n)", "explanation": "Binary search divides the search space in half at every step."},
        {"id": 2, "question": "Which data structure is used for BFS (Breadth First Search)?", "options": ["Stack", "Queue", "Heap", "Tree"], "correct_answer": "Queue", "explanation": "BFS uses a Queue to explore nodes level by level."},
        {"id": 3, "question": "Which sorting algorithm has the best worst-case time complexity?", "options": ["Bubble Sort", "Quick Sort", "Merge Sort", "Insertion Sort"], "correct_answer": "Merge Sort", "explanation": "Merge Sort always runs in O(n log n), whereas Quick Sort can degrade to O(n^2)."},
        {"id": 4, "question": "What is the worst-case time complexity of looking up a key in a Hash Table?", "options": ["O(1)", "O(n)", "O(log n)", "O(n^2)"], "correct_answer": "O(n)", "explanation": "In the worst case (all keys collide), a hash table lookup becomes linear O(n)."},
        {"id": 5, "question": "Stack follows which order?", "options": ["LIFO", "FIFO", "Random", "Priority"], "correct_answer": "LIFO", "explanation": "Last In, First Out."},
        {"id": 6, "question": "Which data structure is best for implementing a Priority Queue?", "options": ["Array", "Linked List", "Heap", "Stack"], "correct_answer": "Heap", "explanation": "Heaps allow access to the max/min element in O(1) and insertion/deletion in O(log n)."},
        {"id": 7, "question": "A graph with no cycles is called a:", "options": ["Tree", "Bipartite", "Connected", "Complete"], "correct_answer": "Tree", "explanation": "A connected acyclic graph is a tree."},
        {"id": 8, "question": "In a BST, the inorder traversal yields values in:", "options": ["Increasing order", "Decreasing order", "Random order", "Level order"], "correct_answer": "Increasing order", "explanation": "Inorder traversal of a Binary Search Tree produces sorted output."},
        {"id": 9, "question": "What is the minimum number of stacks required to implement a Queue?", "options": ["1", "2", "3", "4"], "correct_answer": "2", "explanation": "One stack for enqueue, one for dequeue operations."},
        {"id": 10, "question": "Which algorithm is used to find the shortest path in a weighted graph?", "options": ["BFS", "DFS", "Dijkstra's", "Prim's"], "correct_answer": "Dijkstra's", "explanation": "Dijkstra's algorithm finds the shortest path from a source node."},
        {"id": 11, "question": "The height of a balanced binary tree with N nodes is:", "options": ["N", "log N", "N^2", "N/2"], "correct_answer": "log N", "explanation": "Balanced trees have logarithmic height."},
        {"id": 12, "question": "Postfix expression of: A + B * C", "options": ["A B C * +", "A B + C *", "+ A * B C", "A B C + *"], "correct_answer": "A B C * +", "explanation": "Multiplication has higher precedence: B C *, then + A."},
        {"id": 13, "question": "Which of these is NOT a linear data structure?", "options": ["Array", "LinkedList", "Queue", "Tree"], "correct_answer": "Tree", "explanation": "Trees are hierarchical (non-linear) data structures."},
        {"id": 14, "question": "What is the space complexity of Merge Sort?", "options": ["O(1)", "O(n)", "O(log n)", "O(n log n)"], "correct_answer": "O(n)", "explanation": "Merge sort requires O(n) auxiliary space for the temporary arrays."},
        {"id": 15, "question": "Detecting a cycle in a linked list can be done using:", "options": ["Binary Search", "Floyd's Cycle-Finding Algorithm", "KMP Algorithm", "Kadane's Algorithm"], "correct_answer": "Floyd's Cycle-Finding Algorithm", "explanation": "Also known as the 'Tortoise and Hare' algorithm."}
    ],
    "Computer Networks": [
        {"id": 1, "question": "Which layer of the OSI model is responsible for routing?", "options": ["Physical", "Data Link", "Network", "Transport"], "correct_answer": "Network", "explanation": "The Network layer handles routing and logical addressing (IP)."},
        {"id": 2, "question": "Which protocol is connectionless?", "options": ["TCP", "UDP", "FTP", "HTTP"], "correct_answer": "UDP", "explanation": "User Datagram Protocol (UDP) sends packets without establishing a connection."},
        {"id": 3, "question": "IPv4 addresses are how many bits long?", "options": ["32", "64", "128", "16"], "correct_answer": "32", "explanation": "IPv4 uses 32-bit addresses."},
        {"id": 4, "question": "HTTP uses which port by default?", "options": ["21", "25", "80", "443"], "correct_answer": "80", "explanation": "Port 80 is standard for HTTP traffic."},
        {"id": 5, "question": "Which device operates at the Data Link Layer?", "options": ["Hub", "Router", "Switch", "Repeater"], "correct_answer": "Switch", "explanation": "Switches operate at Layer 2 (Data Link) using MAC addresses."},
        {"id": 6, "question": "DNS is used to:", "options": ["Route packets", "Resolve domain names to IP addresses", "Encrypt data", "Transfer files"], "correct_answer": "Resolve domain names to IP addresses", "explanation": "Domain Name System translates human-readable names to IPs."},
        {"id": 7, "question": "What is the loopback address?", "options": ["192.168.1.1", "127.0.0.1", "255.255.255.0", "10.0.0.1"], "correct_answer": "127.0.0.1", "explanation": "127.0.0.1 is reserved for loopback (localhost)."},
        {"id": 8, "question": "Which command is used to check connectivity?", "options": ["ipconfig", "ping", "netstat", "tracert"], "correct_answer": "ping", "explanation": "Ping sends ICMP echo requests to test reachability."},
        {"id": 9, "question": "MAC address is also known as:", "options": ["Logical Address", "Physical Address", "Port Address", "Network Address"], "correct_answer": "Physical Address", "explanation": "MAC addresses are burned into the network hardware."},
        {"id": 10, "question": "Which topology uses a central hub?", "options": ["Bus", "Ring", "Star", "Mesh"], "correct_answer": "Star", "explanation": "In Star topology, all nodes connect to a central device."},
        {"id": 11, "question": "What does DHCP stand for?", "options": ["Dynamic Host Configuration Protocol", "Domain Host Control Protocol", "Data Host Central Protocol", "None"], "correct_answer": "Dynamic Host Configuration Protocol", "explanation": "DHCP automatically assigns IP addresses to devices."},
        {"id": 12, "question": "HTTPS uses which port?", "options": ["80", "443", "21", "22"], "correct_answer": "443", "explanation": "Port 443 is the standard for secure web traffic (HTTPS)."},
        {"id": 13, "question": "Which layer provides end-to-end delivery?", "options": ["Network", "Transport", "Session", "Application"], "correct_answer": "Transport", "explanation": "The Transport layer (Layer 4) ensures data arrives completely at the destination."},
        {"id": 14, "question": "Error detection at the Data Link layer is done by:", "options": ["Bit stuffing", "Cyclic Redundancy Check (CRC)", "Hamming codes", "Equalization"], "correct_answer": "Cyclic Redundancy Check (CRC)", "explanation": "CRC is a common error-detecting code."},
        {"id": 15, "question": "Which protocol is used for sending email?", "options": ["POP3", "IMAP", "SMTP", "HTTP"], "correct_answer": "SMTP", "explanation": "Simple Mail Transfer Protocol (SMTP) is used to send emails."}
    ],
    "Aptitude": [
        {"id": 1, "question": "If a car travels 60 km in 1.5 hours, what is its speed?", "options": ["30 km/h", "40 km/h", "45 km/h", "50 km/h"], "correct_answer": "40 km/h", "explanation": "Speed = Distance/Time = 60 / 1.5 = 40."},
        {"id": 2, "question": "What is 20% of 500?", "options": ["50", "100", "150", "200"], "correct_answer": "100", "explanation": "0.20 * 500 = 100."},
        {"id": 3, "question": "Find the next number: 2, 4, 8, 16, ...", "options": ["24", "30", "32", "64"], "correct_answer": "32", "explanation": "Powers of 2 (2^1, 2^2, 2^3, 2^4...)."},
        {"id": 4, "question": "Cost Price = 100, Selling Price = 120. Profit %?", "options": ["10%", "20%", "25%", "15%"], "correct_answer": "20%", "explanation": "Profit = 20. (20/100)*100 = 20%."},
        {"id": 5, "question": "The sum of angles in a triangle is:", "options": ["90", "180", "360", "270"], "correct_answer": "180", "explanation": "A fundamental property of Euclidean geometry."},
        {"id": 6, "question": "A coin is tossed. What is the probability of Heads?", "options": ["1/2", "1/3", "1/4", "1"], "correct_answer": "1/2", "explanation": "Two possible outcomes: Heads or Tails."},
        {"id": 7, "question": "Odd one out: Circle, Square, Rectangle, Triangle", "options": ["Circle", "Square", "Rectangle", "Triangle"], "correct_answer": "Circle", "explanation": "Circle is the only shape with no corners/straight lines."},
        {"id": 8, "question": "A works in 4 days, B in 4 days. Together they work in?", "options": ["2 days", "4 days", "8 days", "1 day"], "correct_answer": "2 days", "explanation": "1/A + 1/B = 1/4 + 1/4 = 2/4 = 1/2. So 2 days."},
        {"id": 9, "question": "LCM of 4 and 5 is?", "options": ["10", "20", "15", "9"], "correct_answer": "20", "explanation": "4 and 5 are coprime, so LCM is 4*5 = 20."},
        {"id": 10, "question": "Simple Interest on 1000 at 10% for 1 year?", "options": ["10", "100", "110", "1000"], "correct_answer": "100", "explanation": "PTR/100 = (1000*1*10)/100 = 100."},
        {"id": 11, "question": "What comes next? A, C, E, G, ...", "options": ["H", "I", "J", "K"], "correct_answer": "I", "explanation": "Skipping one letter: A(b)C(d)E(f)G(h)I."},
        {"id": 12, "question": "Cube root of 64?", "options": ["2", "3", "4", "8"], "correct_answer": "4", "explanation": "4*4*4 = 64."},
        {"id": 13, "question": "Binary representation of 5?", "options": ["100", "101", "110", "111"], "correct_answer": "101", "explanation": "4(1) + 2(0) + 1(1) = 5."},
        {"id": 14, "question": "Speed = ?", "options": ["Distance x Time", "Distance / Time", "Time / Distance", "Mass x Accel"], "correct_answer": "Distance / Time", "explanation": "Standard physics formula."},
        {"id": 15, "question": "Average of 10, 20, 30?", "options": ["15", "20", "25", "30"], "correct_answer": "20", "explanation": "(10+20+30)/3 = 60/3 = 20."}
    ]
}

# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def clean_gemini_json_text(text: str) -> str:
    """
    Remove possible ```json fences and return raw JSON string.
    """
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        for part in parts:
            p = part.strip()
            if p.startswith("json"):
                return p[4:].strip()
            if p.startswith("[") or p.startswith("{"):
                return p
    return text

def get_questions(subject):
    """Retrieves 15 questions via AI or Static Fallback"""
    if model:
        prompt = f"""
        Generate 15 challenging multiple-choice questions (MCQs) for a Placement Aptitude Test on the subject: '{subject}'.
        Format the output strictly as a JSON array of objects with keys: id, question, options, correct_answer, explanation.
        IMPORTANT: Return ONLY the raw JSON string.
        """
        try:
            response = model.generate_content(prompt)
            text = response.text or ""
            text = clean_gemini_json_text(text)
            questions = json.loads(text)
            if isinstance(questions, list) and len(questions) > 0:
                return questions
        except Exception as e:
            print(f"⚠️ AI Failed: {e}")

    # Fallback
    return PROFESSIONAL_DATA.get(subject, [])

# ==========================================
# 5. ROUTES
# ==========================================

@app.route('/')
def index():
    if 'username' in session: return redirect(url_for('dashboard'))
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        
        # Check Admin
        if username == 'admin' and password == 'admin123':
            session['username'] = 'admin'
            session['role'] = 'admin'
            return redirect(url_for('admin_panel'))
        
        # Check Student
        user = users_db.get(username)
        if user and user['password'] == password:
            session['username'] = username
            session['role'] = user['role']
            return redirect(url_for('dashboard'))
        else:
            return render_template('login.html', error="Invalid credentials")
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        users_db[username] = {'password': password, 'role': 'student'}
        db_data = {'users': users_db, 'results': results_db}
        save_db(db_data)
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/dashboard')
def dashboard():
    if 'username' not in session: return redirect(url_for('login'))
    if session.get('role') == 'admin': return redirect(url_for('admin_panel'))
    
    # Check user history in results_db
    user_results = [r for r in results_db if r['username'] == session['username']]
    has_taken_quiz = len(user_results) > 0
    
    weak_areas = []
    if has_taken_quiz:
        latest = user_results[-1]
        if latest['percentage'] < 60:
            weak_areas = [f"Basics of {latest['subject']}", "Fundamental Concepts", "Speed & Accuracy"]
        else:
            weak_areas = ["Advanced Topics", "System Design", "Mock Interviews"]

    return render_template('dashboard.html', 
                           username=session['username'],
                           has_taken_quiz=has_taken_quiz,
                           weak_areas=weak_areas)

@app.route('/quiz_selection')
def quiz_selection():
    if 'username' not in session: return redirect(url_for('login'))
    return render_template('quiz_selection.html')

@app.route('/start_quiz/<subject>')
def start_quiz(subject):
    if 'username' not in session: return redirect(url_for('login'))
    questions = get_questions(subject)
    session['current_quiz_data'] = questions
    return render_template('quiz.html', subject=subject, questions=questions)

@app.route('/submit_quiz', methods=['POST'])
def submit_quiz():
    if 'username' not in session: return jsonify({'error': 'Unauthorized'}), 401
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'Invalid JSON'}), 400
            
        subject = data.get('subject', 'General')
        user_answers = data.get('answers', {})
        time_taken = float(data.get('time_taken', 0))
        
        quiz_data = session.get('current_quiz_data', [])
        score = 0
        results_detail = []
        
        for q in quiz_data:
            qid = str(q['id'])
            user_ans = user_answers.get(qid)
            correct_ans = q['correct_answer']
            
            is_correct = (user_ans == correct_ans)
            if is_correct: score += 1
            
            results_detail.append({
                'question': q['question'],
                'selected': user_ans,
                'correct': correct_ans,
                'is_correct': is_correct,
                'explanation': q.get('explanation', '')
            })
        
        total = len(quiz_data) if quiz_data else 1
        percentage = (score / total) * 100
        
        # Save to memory and file
        results_db.append({
            'username': session['username'],
            'subject': subject,
            'score': score,
            'total': total,
            'percentage': percentage,
            'time_taken': time_taken
        })
        save_db({'users': users_db, 'results': results_db})
        
        session['last_result'] = {
            'score': score,
            'total': total,
            'percentage': percentage,
            'subject': subject,
            'details': results_detail,
            'time_taken': round(time_taken, 2)
        }
        return jsonify({'status': 'success', 'redirect': url_for('result')})
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/result')
def result():
    if 'username' not in session: return redirect(url_for('login'))
    data = session.get('last_result')
    if not data: return redirect(url_for('dashboard'))
    return render_template('result.html', data=data)

@app.route('/admin')
def admin_panel():
    if 'username' not in session or session.get('role') != 'admin': return redirect(url_for('login'))
    
    total_students = len([u for u in users_db.values() if u['role'] == 'student'])
    total_attempts = len(results_db)
    avg = sum([r['percentage'] for r in results_db]) / total_attempts if total_attempts else 0
    stats = {'students': total_students, 'attempts': total_attempts, 'avg_score': round(avg, 2)}
    
    # Pass 'recent_results' to the template
    recent_results = results_db[-10:][::-1]
    
    return render_template('admin_dashboard.html', stats=stats, recent_results=recent_results)

@app.route('/tutorials')
def tutorials(): return render_template('tutorials.html')

@app.route('/prerequisites')
def prerequisites(): return render_template('prerequisites.html')

# ==========================================
# 6. ML & DL (Optional)
# ==========================================
@app.route('/check_subjective', methods=['POST'])
def check_subjective():
    if not dl_model: return jsonify({'error': 'DL Model not loaded'}), 500
    try:
        data = request.get_json()
        u = data.get('user_answer', '')
        c = data.get('correct_answer', '')
        emb1 = dl_model.encode(u, convert_to_tensor=True)
        emb2 = dl_model.encode(c, convert_to_tensor=True)
        sim = util.pytorch_cos_sim(emb1, emb2).item()
        return jsonify({'status': 'success', 'similarity_score': sim, 'is_correct': sim >= 0.7})
    except Exception as e: return jsonify({'error': str(e)}), 400

@app.route('/predict_placement', methods=['POST'])
def predict_placement():
    if not placement_model: return jsonify({'error': 'Model not loaded'}), 500
    try:
        return jsonify({'status': 'success', 'placement_chance': 85}) 
    except: return jsonify({'error': 'Error'}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
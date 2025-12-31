"""
Exercise 4.1: Microsoft GraphRAG Setup & First Index
=====================================================

Goal: Install, configure, and run your first GraphRAG indexing pipeline.

This exercise will help you:
1. Set up the GraphRAG environment
2. Understand configuration options
3. Create your first knowledge graph from healthcare text

Time: ~1.5 hours (includes indexing time)
"""

import os
import subprocess
import sys
from pathlib import Path

# =============================================================================
# STEP 1: Environment Setup
# =============================================================================

def check_prerequisites():
    """Check if prerequisites are installed."""
    print("🔍 Checking prerequisites...")
    
    checks = []
    
    # Check Python version
    py_version = sys.version_info
    if py_version >= (3, 10):
        checks.append(("Python 3.10+", True, f"{py_version.major}.{py_version.minor}"))
    else:
        checks.append(("Python 3.10+", False, f"{py_version.major}.{py_version.minor}"))
    
    # Check if graphrag is installed
    try:
        import graphrag
        checks.append(("graphrag", True, graphrag.__version__ if hasattr(graphrag, '__version__') else "installed"))
    except ImportError:
        checks.append(("graphrag", False, "not installed"))
    
    # Check OpenAI key
    if os.getenv("OPENAI_API_KEY"):
        key = os.getenv("OPENAI_API_KEY")
        masked = key[:8] + "..." + key[-4:] if len(key) > 12 else "***"
        checks.append(("OPENAI_API_KEY", True, masked))
    else:
        checks.append(("OPENAI_API_KEY", False, "not set"))
    
    # Print results
    print("\n  Prerequisites Check:")
    print("  " + "-" * 50)
    all_good = True
    for name, status, value in checks:
        icon = "✅" if status else "❌"
        print(f"  {icon} {name}: {value}")
        if not status:
            all_good = False
    
    return all_good


def install_graphrag():
    """Install GraphRAG and dependencies."""
    print("\n📦 Installing GraphRAG...")
    print("   This may take a few minutes...\n")
    
    # Install from requirements.txt
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", "../requirements.txt"], 
                   check=True)
    
    print("\n✅ Installation complete!")


# =============================================================================
# STEP 2: Initialize GraphRAG Project
# =============================================================================

def setup_graphrag_project():
    """Set up a GraphRAG project structure."""
    
    project_dir = Path("./healthcare_graphrag")
    input_dir = project_dir / "input"
    
    # Create directories
    project_dir.mkdir(exist_ok=True)
    input_dir.mkdir(exist_ok=True)
    
    print(f"\n📁 Created project structure at: {project_dir.absolute()}")
    print(f"   └── input/  (place your documents here)")
    
    return project_dir, input_dir


# =============================================================================
# STEP 3: Sample Healthcare Data
# =============================================================================

SAMPLE_HEALTHCARE_DOCS = [
    {
        "filename": "diabetes_management.txt",
        "content": """
# Type 2 Diabetes Management Guidelines

## Overview
Type 2 Diabetes Mellitus is a chronic metabolic disorder characterized by insulin resistance and relative insulin deficiency. Effective management requires a comprehensive approach including lifestyle modifications, pharmacotherapy, and regular monitoring.

## First-Line Treatment
Metformin remains the first-line pharmacological treatment for Type 2 Diabetes. It works by reducing hepatic glucose production and improving insulin sensitivity. The typical starting dose is 500mg twice daily, titrated to a maximum of 2000mg daily.

Key considerations for Metformin:
- Monitor kidney function (eGFR) before initiation and periodically
- Contraindicated in patients with eGFR less than 30 mL/min/1.73m²
- Hold before procedures involving contrast dye
- Common side effects include gastrointestinal upset

## Second-Line Agents
When Metformin alone is insufficient (HbA1c remains above 7% after 3 months), second-line agents should be added:

### SGLT2 Inhibitors (e.g., Empagliflozin, Dapagliflozin)
- Mechanism: Block glucose reabsorption in kidneys
- Benefits: Weight loss, blood pressure reduction, cardiovascular protection
- Recommended in patients with heart failure or chronic kidney disease
- Adverse effects: Genital mycotic infections, risk of diabetic ketoacidosis

### GLP-1 Receptor Agonists (e.g., Semaglutide, Liraglutide)
- Mechanism: Enhance glucose-dependent insulin secretion
- Benefits: Significant weight loss, cardiovascular benefits
- Administered via injection (weekly or daily depending on agent)
- Common side effects: Nausea, vomiting (usually transient)

### DPP-4 Inhibitors (e.g., Sitagliptin, Linagliptin)
- Mechanism: Increase incretin levels
- Benefits: Weight neutral, well tolerated
- Oral administration, once daily
- Generally safe but less potent than SGLT2i or GLP-1 RA

## Monitoring
- HbA1c: Every 3-6 months
- Fasting glucose: As needed
- Annual screening: Eye exam, foot exam, kidney function, lipid panel
- Blood pressure monitoring at each visit

## Special Populations
Patients with cardiovascular disease: Prefer SGLT2 inhibitors or GLP-1 agonists
Patients with CKD: SGLT2 inhibitors provide renal protection (if eGFR > 20)
Elderly patients: Consider less stringent HbA1c targets, avoid hypoglycemia
"""
    },
    {
        "filename": "hypertension_guidelines.txt",
        "content": """
# Hypertension Treatment Guidelines

## Definition and Targets
Hypertension is defined as systolic blood pressure ≥130 mmHg or diastolic blood pressure ≥80 mmHg. The treatment target for most adults is <130/80 mmHg.

## Risk Assessment
Cardiovascular risk factors to consider:
- Age (men >55, women >65)
- Smoking
- Diabetes
- Dyslipidemia
- Family history of premature cardiovascular disease
- Obesity
- Chronic kidney disease

## Lifestyle Modifications
All patients should receive lifestyle counseling:
- DASH diet (rich in fruits, vegetables, low-fat dairy)
- Sodium restriction (<2.3g/day, ideally <1.5g/day)
- Physical activity (150 minutes moderate aerobic per week)
- Weight management
- Alcohol moderation
- Smoking cessation

## Pharmacological Treatment

### First-Line Medications
1. ACE Inhibitors (e.g., Lisinopril, Enalapril)
   - Preferred in diabetes, heart failure, CKD with proteinuria
   - Monitor potassium and creatinine
   - Contraindicated in pregnancy
   - May cause dry cough (switch to ARB if intolerable)

2. Angiotensin Receptor Blockers (ARBs) (e.g., Losartan, Valsartan)
   - Alternative to ACE inhibitors
   - Similar benefits, better tolerated
   - Do NOT combine with ACE inhibitors

3. Calcium Channel Blockers (e.g., Amlodipine, Diltiazem)
   - Dihydropyridines: Amlodipine (preferred), may cause edema
   - Non-dihydropyridines: Diltiazem, Verapamil (avoid in heart failure)

4. Thiazide Diuretics (e.g., Chlorthalidone, Hydrochlorothiazide)
   - Effective, low cost
   - Monitor electrolytes
   - May worsen glucose tolerance

### Combination Therapy
Many patients require 2 or more medications. Effective combinations:
- ACE inhibitor + Calcium channel blocker
- ACE inhibitor + Thiazide diuretic
- ARB + Calcium channel blocker
- Avoid: ACE inhibitor + ARB (increased adverse effects, no benefit)

## Special Considerations
Heart Failure: ACE inhibitor/ARB + Beta blocker (Carvedilol, Metoprolol succinate)
Diabetes: ACE inhibitor or ARB preferred (renal protection)
CKD: ACE inhibitor or ARB for proteinuria; adjust doses for renal function
African American patients: CCB or Thiazide often more effective as monotherapy
"""
    },
    {
        "filename": "heart_failure_management.txt",
        "content": """
# Heart Failure Management (HFrEF)

## Definition
Heart Failure with Reduced Ejection Fraction (HFrEF) is defined as left ventricular ejection fraction (LVEF) ≤40%. It results from impaired ventricular contraction leading to inadequate cardiac output.

## Symptoms and Signs
- Dyspnea (shortness of breath)
- Orthopnea (difficulty breathing when lying flat)
- Paroxysmal nocturnal dyspnea
- Fatigue and exercise intolerance
- Peripheral edema
- Elevated jugular venous pressure
- S3 gallop

## Guideline-Directed Medical Therapy (GDMT)

### Foundational Therapy - The Four Pillars
All patients with HFrEF should receive:

1. ACE Inhibitor or ARB (or ARNI)
   - Lisinopril, Enalapril (ACE inhibitors)
   - Losartan, Valsartan (ARBs)
   - Sacubitril/Valsartan (ARNI) - preferred if tolerated
   - Reduces mortality and hospitalizations

2. Beta Blocker
   - Carvedilol, Metoprolol succinate, or Bisoprolol
   - Start low, titrate slowly
   - Target heart rate <70 bpm
   - Proven mortality benefit

3. Mineralocorticoid Receptor Antagonist (MRA)
   - Spironolactone or Eplerenone
   - Monitor potassium closely
   - Contraindicated if K+ >5.0 or severe renal dysfunction

4. SGLT2 Inhibitor
   - Dapagliflozin or Empagliflozin
   - Benefit regardless of diabetes status
   - Reduces hospitalizations and cardiovascular death
   - Relatively new addition to guidelines

### Additional Therapies
- Diuretics: For volume management (no mortality benefit)
  - Furosemide most common
  - Adjust based on congestion status
- Hydralazine + Isosorbide Dinitrate: Alternative if ACE/ARB not tolerated
- Ivabradine: If heart rate remains >70 despite maximized beta blocker

## Device Therapy
- ICD: For primary prevention if LVEF ≤35%
- CRT: If LVEF ≤35% and QRS >150ms with LBBB

## Monitoring
- Weight daily (alert if >3 lb gain in 1-2 days)
- Fluid restriction (1.5-2L daily in advanced HF)
- Sodium restriction
- Regular BNP/NT-proBNP monitoring
- Periodic echocardiography

## Prognosis
Heart failure is a progressive condition. GDMT significantly improves survival and quality of life. Regular follow-up and medication optimization are essential.
"""
    },
    {
        "filename": "drug_interactions.txt",
        "content": """
# Important Drug Interactions in Cardiometabolic Disease

## ACE Inhibitors and ARBs

### ACE Inhibitor + ARB Combination
- Severity: Major
- Effect: Increased risk of hypotension, hyperkalemia, and renal dysfunction
- Recommendation: AVOID combination. No additional benefit, increased harm.

### ACE Inhibitors + Potassium-Sparing Diuretics
- Severity: Moderate to Major
- Effect: Risk of hyperkalemia
- Management: Monitor potassium closely, especially in CKD

### ACE Inhibitors + NSAIDs
- Severity: Moderate
- Effect: Reduced antihypertensive effect, increased renal risk
- Management: Avoid chronic NSAID use; use lowest effective dose if needed

## Diabetes Medications

### Metformin + Contrast Media
- Severity: Major
- Effect: Risk of lactic acidosis
- Management: Hold Metformin 48 hours before and after contrast procedures
- Resume when renal function confirmed stable

### SGLT2 Inhibitors + Loop Diuretics
- Severity: Moderate
- Effect: Increased risk of volume depletion and hypotension
- Management: May need to reduce diuretic dose; ensure adequate hydration

### GLP-1 Agonists + Insulin
- Severity: Moderate
- Effect: Increased hypoglycemia risk
- Management: Consider reducing insulin dose by 20% when initiating GLP-1

## Beta Blockers

### Beta Blockers + Non-Dihydropyridine CCBs
- Severity: Major
- Effect: Risk of severe bradycardia and heart block
- Drugs involved: Beta blockers with Verapamil or Diltiazem
- Management: Avoid combination; if necessary, close monitoring required

### Beta Blockers + Diabetes Medications
- Severity: Moderate
- Effect: May mask hypoglycemia symptoms (except sweating)
- Management: Patient education about hypoglycemia awareness

## Anticoagulants and Antiplatelets

### Warfarin + Many Antibiotics
- Severity: Moderate to Major
- Effect: Altered INR (increased or decreased depending on antibiotic)
- Management: Increased INR monitoring during antibiotic therapy

### DOACs + Strong CYP3A4 Inhibitors
- Severity: Major
- Effect: Increased DOAC levels, bleeding risk
- Management: Avoid combination or dose adjustment

## Key Points for Clinical Practice
1. Always check for interactions when starting new medications
2. Monitor renal function and electrolytes with cardiovascular medications
3. Educate patients about signs of adverse effects
4. Use clinical decision support tools at point of prescribing
5. Special caution in elderly and patients with multiple comorbidities
"""
    },
    {
        "filename": "ckd_diabetes.txt",
        "content": """
# Chronic Kidney Disease in Diabetic Patients

## Epidemiology
Approximately 40% of patients with diabetes develop Diabetic Kidney Disease (DKD), making diabetes the leading cause of end-stage renal disease. Early detection and intervention are crucial for slowing progression.

## Screening and Diagnosis
Annual screening for all diabetic patients:
- Urine albumin-to-creatinine ratio (UACR)
  - Normal: <30 mg/g
  - Moderately increased albuminuria: 30-300 mg/g
  - Severely increased albuminuria: >300 mg/g
- Estimated GFR (eGFR)
  - Stage 1: ≥90 (with kidney damage)
  - Stage 2: 60-89
  - Stage 3a: 45-59
  - Stage 3b: 30-44
  - Stage 4: 15-29
  - Stage 5: <15

## Comprehensive Management

### Glycemic Control
- Target HbA1c typically <7%, may individualize
- Metformin: Adjust dose for eGFR
  - eGFR 30-45: Reduce dose, max 1000mg daily
  - eGFR <30: Discontinue
- SGLT2 inhibitors: Can initiate if eGFR >20, continue until dialysis
- GLP-1 agonists: Safe in CKD, provide renal benefit

### Blood Pressure Control
- Target: <130/80 mmHg (may be lower with significant proteinuria)
- ACE inhibitor or ARB: First-line for albuminuria
  - Proven to slow DKD progression
  - Monitor creatinine and potassium after initiation
  - Up to 30% creatinine rise acceptable initially
- Do NOT combine ACE inhibitor with ARB

### Novel Therapies for DKD
#### Finerenone (Nonsteroidal MRA)
- Indicated for DKD with albuminuria
- Reduces cardiovascular events and CKD progression
- Additional to ACE/ARB therapy
- Monitor potassium (risk of hyperkalemia)

#### SGLT2 Inhibitors
- Dapagliflozin and Empagliflozin have dedicated renal outcome trials
- Benefits independent of glucose lowering
- Reduce albuminuria, slow eGFR decline
- Continue even as eGFR declines below 20

### Lipid Management
- Statins for cardiovascular risk reduction
- Target LDL based on cardiovascular risk

### Anemia Management
- Check hemoglobin, iron studies annually in CKD stage 3+
- Iron supplementation if deficient
- ESA therapy if Hgb <10 g/dL despite iron repletion

## Medications to Avoid or Use with Caution
- NSAIDs: Nephrotoxic, avoid in CKD
- Contrast media: Risk of contrast-induced nephropathy
  - Hydration before/after procedures
  - Avoid unnecessary contrast studies
- Certain antibiotics: Adjust doses (aminoglycosides, vancomycin)
- Metformin: Per eGFR guidelines above

## Referral to Nephrology
Consider referral when:
- eGFR <30 or rapidly declining
- Persistent significant proteinuria
- Difficult to control blood pressure
- Recurrent hyperkalemia
- Uncertainty about diagnosis (non-diabetic kidney disease)

## Patient Education
- Importance of medication adherence
- Dietary modifications (sodium, protein, potassium as needed)
- Blood pressure monitoring at home
- Recognition of warning signs (edema, fatigue, decreased urine output)
"""
    }
]


def create_sample_data(input_dir: Path):
    """Create sample healthcare documents for indexing."""
    
    print("\n📄 Creating sample healthcare documents...")
    
    for doc in SAMPLE_HEALTHCARE_DOCS:
        filepath = input_dir / doc["filename"]
        with open(filepath, "w") as f:
            f.write(doc["content"].strip())
        print(f"   ✅ Created: {doc['filename']}")
    
    print(f"\n   Total: {len(SAMPLE_HEALTHCARE_DOCS)} documents created")
    return len(SAMPLE_HEALTHCARE_DOCS)


# =============================================================================
# STEP 4: GraphRAG Configuration
# =============================================================================

GRAPHRAG_SETTINGS = """
encoding_model: cl100k_base
skip_workflows: []
llm:
  api_key: ${OPENAI_API_KEY}
  type: openai_chat
  model: gpt-4o-mini
  model_supports_json: true
  max_tokens: 4000
  temperature: 0
  top_p: 1
  request_timeout: 180.0
  api_base: null
  api_version: null
  organization: null
  deployment_name: null
  tokens_per_minute: 150000
  requests_per_minute: 10000
  max_retries: 10
  max_retry_wait: 10.0
  sleep_on_rate_limit_recommendation: true
  concurrent_requests: 25

parallelization:
  stagger: 0.3
  num_threads: 50

async_mode: threaded

embeddings:
  async_mode: threaded
  llm:
    api_key: ${OPENAI_API_KEY}
    type: openai_embedding
    model: text-embedding-3-small
    api_base: null
    api_version: null
    organization: null
    deployment_name: null
    tokens_per_minute: 350000
    requests_per_minute: 10000
    max_retries: 10
    max_retry_wait: 10.0
    sleep_on_rate_limit_recommendation: true
    concurrent_requests: 25

chunks:
  size: 1200
  overlap: 100
  group_by_columns: [id]

input:
  type: file
  file_type: text
  base_dir: "input"
  file_encoding: utf-8
  file_pattern: ".*\\\\.txt$"

cache:
  type: file
  base_dir: "cache"

storage:
  type: file
  base_dir: "output"

reporting:
  type: file
  base_dir: "output"

entity_extraction:
  prompt: null
  entity_types: [medication, condition, drug_class, symptom, lab_test, procedure, treatment_guideline]
  max_gleanings: 1

summarize_descriptions:
  prompt: null
  max_length: 500

claim_extraction:
  enabled: false
  prompt: null
  description: "Any medical claims, recommendations, or guidelines stated in the text."
  max_gleanings: 1

community_reports:
  prompt: null
  max_length: 2000
  max_input_length: 8000

cluster_graph:
  max_cluster_size: 10

embed_graph:
  enabled: false

umap:
  enabled: false

snapshots:
  graphml: true
  raw_entities: true
  top_level_nodes: true

local_search:
  text_unit_prop: 0.5
  community_prop: 0.1
  conversation_history_max_turns: 5
  top_k_mapped_entities: 10
  top_k_relationships: 10
  llm_temperature: 0
  llm_top_p: 1
  llm_n: 1
  max_tokens: 12000

global_search:
  llm_temperature: 0
  llm_top_p: 1
  llm_n: 1
  max_tokens: 12000
  data_max_tokens: 12000
  map_max_tokens: 1000
  reduce_max_tokens: 2000
  concurrency: 32
"""


def create_configuration(project_dir: Path):
    """Create GraphRAG configuration file."""
    
    settings_file = project_dir / "settings.yaml"
    
    with open(settings_file, "w") as f:
        f.write(GRAPHRAG_SETTINGS)
    
    print(f"\n⚙️  Created configuration: {settings_file}")
    print("""
   Key settings:
   - Model: gpt-4o-mini (cost-effective)
   - Embedding: text-embedding-3-small
   - Chunk size: 1200 tokens
   - Entity types: medication, condition, drug_class, symptom, lab_test, procedure
   - GraphML snapshots: enabled (for visualization)
    """)
    
    return settings_file


# =============================================================================
# STEP 5: Run Indexing
# =============================================================================

def run_indexing(project_dir: Path):
    """Run the GraphRAG indexing pipeline."""
    
    print("\n" + "=" * 60)
    print("🚀 RUNNING GRAPHRAG INDEXING PIPELINE")
    print("=" * 60)
    print("""
This will:
1. Load documents from input/
2. Chunk the documents
3. Extract entities and relationships using LLM
4. Build the knowledge graph
5. Detect communities
6. Generate community summaries
7. Create embeddings

This may take 5-15 minutes depending on document size.
Watch for progress updates...
    """)
    
    # Change to project directory and run indexing
    original_dir = os.getcwd()
    os.chdir(project_dir)
    
    try:
        # Run graphrag index command
        cmd = [sys.executable, "-m", "graphrag.index", "--root", "."]
        print(f"\n   Running: {' '.join(cmd)}\n")
        
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        
        # Stream output
        for line in iter(process.stdout.readline, ''):
            print(f"   {line}", end='')
        
        process.wait()
        
        if process.returncode == 0:
            print("\n✅ Indexing completed successfully!")
        else:
            print(f"\n❌ Indexing failed with return code: {process.returncode}")
            
    finally:
        os.chdir(original_dir)


# =============================================================================
# STEP 6: Verify Output
# =============================================================================

def verify_output(project_dir: Path):
    """Verify the indexing output."""
    
    output_dir = project_dir / "output"
    
    print("\n" + "=" * 60)
    print("📊 INDEXING OUTPUT VERIFICATION")
    print("=" * 60)
    
    if not output_dir.exists():
        print("❌ Output directory not found. Indexing may have failed.")
        return
    
    # Find the latest output
    timestamps = [d for d in output_dir.iterdir() if d.is_dir()]
    if not timestamps:
        print("❌ No output directories found.")
        return
    
    latest = max(timestamps, key=lambda x: x.name)
    artifacts = latest / "artifacts"
    
    print(f"\n   Output location: {latest}")
    print(f"\n   Generated files:")
    
    expected_files = [
        "create_final_entities.parquet",
        "create_final_relationships.parquet", 
        "create_final_communities.parquet",
        "create_final_community_reports.parquet",
        "create_final_text_units.parquet",
    ]
    
    for filename in expected_files:
        filepath = artifacts / filename
        if filepath.exists():
            size = filepath.stat().st_size / 1024  # KB
            print(f"   ✅ {filename} ({size:.1f} KB)")
        else:
            print(f"   ❌ {filename} (not found)")
    
    # Check for GraphML
    graphml_files = list(artifacts.glob("*.graphml"))
    if graphml_files:
        for gf in graphml_files:
            print(f"   ✅ {gf.name} (graph visualization)")
    
    print("\n   You can explore these files in the next exercise!")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Exercise 4.1: Microsoft GraphRAG Setup & First Index")
    print("=" * 70)
    
    # Step 1: Check prerequisites
    if not check_prerequisites():
        print("\n⚠️  Some prerequisites are missing.")
        print("   Please ensure:")
        print("   1. Python 3.10+ is installed")
        print("   2. Run: pip install -r ../requirements.txt")
        print("   3. Set OPENAI_API_KEY in .env file")
        
        response = input("\n   Continue anyway? (y/n): ")
        if response.lower() != 'y':
            sys.exit(1)
    
    # Step 2: Set up project
    project_dir, input_dir = setup_graphrag_project()
    
    # Step 3: Create sample data
    create_sample_data(input_dir)
    
    # Step 4: Create configuration
    create_configuration(project_dir)
    
    # Step 5: Ask before indexing
    print("\n" + "=" * 60)
    print("Ready to run indexing pipeline.")
    print("This will make API calls to OpenAI (estimated cost: $0.50-$2.00)")
    print("=" * 60)
    
    response = input("\nProceed with indexing? (y/n): ")
    if response.lower() == 'y':
        run_indexing(project_dir)
        verify_output(project_dir)
    else:
        print("\nSkipping indexing. You can run it later with:")
        print(f"   cd {project_dir.absolute()}")
        print("   python -m graphrag.index --root .")
    
    print("\n" + "=" * 60)
    print("🎯 NEXT STEPS:")
    print("=" * 60)
    print("""
    1. If indexing completed, proceed to Exercise 5.1 to explore the output
    2. Examine the generated entities, relationships, and communities
    3. Visualize the knowledge graph
    
    Files to explore:
    - output/<timestamp>/artifacts/create_final_entities.parquet
    - output/<timestamp>/artifacts/create_final_relationships.parquet
    - output/<timestamp>/artifacts/*.graphml (for visualization)
    """)

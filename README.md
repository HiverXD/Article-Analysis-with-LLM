# KLUE YNAT Dataset Analysis with LLM project
### Introduction

This project analyzes the KLUE-YNAT dataset using both traditional data analysis and LLM-based methods. We explore word distributions, temporal patterns, and category trends, then fine-tune RoBERTa for news classification. The results highlight dataset characteristics, model behavior, and the importance of data cleaning and interpretability in NLP.

### Zipf’s Law Analysis

![Zipf's Law Graph](/YNAT_classification/figures/zipf%20law.png)

The word distribution in this dataset was analyzed according to **Zipf’s Law**. The regression line slope of **-1.428** indicates a high concentration of top-ranked words and a sharp decline in rare words. The coefficient of determination (**R² = 0.933**) demonstrates strong goodness of fit.

This suggests that the dataset largely follows a Zipfian distribution, providing evidence for assuming such distributions in **text mining, language modeling, and word sampling** applications.

---

### Temporal Word Frequency Distribution

![Zipf's Law Graph](/YNAT_classification/figures/time.png)

The graph visualizes the hourly frequency of the **top 5 words** in the YNAT training data. Time is divided into 24-hour intervals, and occurrences of each word are aggregated for comparison.

Overall, all words show low frequencies before **07:00**, indicating little activity. Two distinct peaks are observed:

**1st Peak (09:00–11:00)**

- `출시` (release): ~220 occurrences around 10–11 AM
- `게시판` (board): ~170 occurrences around 10–11 AM
- `대통령` (president): ~190 occurrences around 11 AM

→ Suggests concentration of **product announcements, notices, and political news** in the morning.

**2nd Peak (15:00–17:00)**

- `대통령` (president): ~150 occurrences around 16–17 PM
- `억원` (billion won): ~130–140 occurrences at 16 PM
- `이란` (Iran): ~95 occurrences at 17 PM

→ Indicates **economic indicators, international issues, and political events** dominating in the afternoon.

After **19:00**, word frequencies drop sharply, and after **21:00**, activity nearly disappears.

This analysis shows that word distributions display **two clear peaks** across the day, implying that **news coverage and online activity are concentrated at specific hours**.

For practical **NLP tasks**, such patterns can be used to detect **news cycles, issue propagation timing, or sudden spikes in specific terms** as early signals of events.

⚠️ However, factors such as **time zone (local vs. UTC), editorial scheduling, duplicated articles, and bot activity** may influence interpretation. Thus, **normalization by document count, weekday/weekend separation, token normalization, and deduplication** are recommended preprocessing steps.

---

### Category-wise Quarterly Trends (2016–2019)

![Zipf's Law Graph](/YNAT_classification/figures/month.png)

The graph illustrates category-level frequency changes per quarter from **Q1 2016 to Q4 2019**, highlighting three major inflection points:

1. **정치 (Politics)**
    - Maintained ~500+ throughout 2016
    - Sharp decline starting **Q1 2017**, then stabilized at mid-levels
    - Reflects reduced concentration of political news.
2. **스포츠 (Sports)**
    - Spiked to ~1000 per quarter during **2018**
    - Gradual decline to ~500–700 range in 2019
    - Suggests temporary surge due to **international events or tournaments**.
3. **세계 (World)**
    - Surged to ~1500 in **Q2 2019**, becoming the top category
    - Continued to stay high afterward
    - Indicates a period dominated by **global issues**.

In summary, **Q1 2017, Q1 2018, and Q1 2019** serve as transition points for **politics’ decline, sports’ surge, and world’s explosive growth**, respectively—explaining large structural shifts in the dataset’s category distribution.

These findings demonstrate that the dataset allows tracking of **topic prevalence over time**. This temporal perspective can be leveraged in **text mining** for:

- Analyzing topic concentration by period
- Cross-validating with external events
- Detecting editorial bias in news production

# Fine-tuning RoBERTa on KLUE-YNAT for News Category Classification

We fine-tuned **roBERTa** on the **KLUE-YNAT** dataset to perform news category classification, aiming to better understand how large language models (LLMs) behave.

## Experiment Setup

```
EPOCHS = 1
LR = 3e-5
BATCH_SIZE = 32
MAX_LEN = 128
SEED = 42
USE_FP16 = True
```


The model converged quickly within a single epoch and achieved **86.9% accuracy** and **86.8% F1 score** on the validation set.

---

## Results

### Confusion Matrix

![Zipf's Law Graph](/YNAT_classification/figures/confusion%20matrix.png)

The per-class performance showed variation:

- The highest accuracy was reached in the **스포츠 (Sports)** category, with **98% accuracy**.
- The lowest accuracy appeared in the **IT/과학 (IT/Science)** category, with **85% accuracy**.
- Misclassifications were most often directed toward the **사회 (Society)** category.
- Within those, the most frequent error was misclassifying **정치 (Politics)** as **사회 (Society)**.

This seems to reflect the **semantic ambiguity** between categories themselves (e.g., overlaps between politics and society).

---

### Token Analysis on Misclassifications

To better understand misclassification patterns, we performed **token frequency analysis** on the misclassified samples.

![Zipf's Law Graph](/YNAT_classification/figures/ynat_valid_true_top20.png)
![Zipf's Law Graph](/YNAT_classification/figures/ynat_valid_miscls_top20.png)

- In the **사회 (Society)** category, the most frequent token was **코로나19 (COVID-19)**.
- Interestingly, in titles that were **misclassified** as **사회 (Society)**, **코로나19 (COVID-19)** also appeared frequently.

This indicates that the model assigned strong weight to **코로나19 (COVID-19)** as an indicator of the **사회 (Society)** category. As a result, whenever articles from other categories contained this token, they were misclassified into **사회 (Society)**.

Another notable token was **게시판 (Bulletin Board)**. This token appeared frequently in the **사회 (Society)** articles, and as a result, the model mistakenly classified other categories containing this token as **사회 (Society)** as well.

This issue arises from the **dataset itself**. In the KLUE-YNAT dataset, some journalists published multiple titles in the format:  
**“[게시판] …기사 제목…” ("[Bulletin Board] …article title…")**.

Although this token is **not semantically important**, it influenced the model’s classification significantly.
This demonstrates the importance of **data cleaning before model training**.

---

## Attention Mechanism Analysis

We explored the functioning of the **self-attention mechanism** using an **entropy-based approach**:

![Zipf's Law Graph](/YNAT_classification/figures/attention%20map.png)

- **High entropy** in attention weights indicates that an attention head is focusing **broadly and diffusely** across many tokens.
- **Low entropy** indicates that the head is focusing **sharply on specific tokens**.

Thus, analyzing **low-entropy heads** can be more insightful for understanding model behavior.

For example, when we provided the article title:  
**“게시판 예보 금융안정 연구자료 웹페이지 개설” ("Bulletin Board forecast financial stability research material website launch")**,

our analysis showed **strong attention** between the tokens:
- **[CLS]** (sentence classification token)
- **게시판 (Bulletin Board)**

This suggests that the model heavily encoded the **게시판 (Bulletin Board)** token when making its classification decision.

---

## Conclusion

Through this project, we gained insights into:
- The behavior of large language models on Korean-language datasets
- The **impact of noisy tokens** such as **게시판 (Bulletin Board)** on classification performance
- The importance of **data cleaning** in achieving reliable model performance
- How the **attention mechanism** can be interpreted using entropy-based analysis

This project helped us better understand language datasets, fine-tuning, and the inner workings of LLMs.

## Contribution

Traditional Data Analysis: Jisoo Jeong(sssatal@kau.kr)
LLM based Data Analysis: Sehoon Kim(sh_hiverxd@yonsei.ac.kr)
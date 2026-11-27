#import "DictationFormat.h"

#include <cctype>
#include <cstring>
#include <string>
#include <vector>

// The speech model returns the words it heard, including false starts.
// This pass revises that text before it is pasted: a later correction replaces
// the phrase it fixes, and a spoken series becomes a list.

static const char *kBullet = "• ";

struct CorrectionMarker {
    const char *phrase;
    bool retract; // Drop the previous phrase. The next words stand on their own.
    bool soft;    // Keep the word when nothing came before it ("Actually, ...").
    bool loose;   // Can correct mid-sentence. The others need their own clause or a comma.
};

// Longer phrases are listed first so "i meant" wins over "i mean".
static const CorrectionMarker kMarkers[] = {
    {"that's a mistake", true, false, false},
    {"that is a mistake", true, false, false},
    {"that was a mistake", true, false, false},
    {"that's wrong", true, false, false},
    {"that is wrong", true, false, false},
    {"that was wrong", true, false, false},
    {"i misspoke", true, false, false},
    {"my mistake", true, false, false},
    {"scratch that", true, false, false},
    {"never mind", true, false, false},
    {"nevermind", true, false, false},
    {"sorry about that", true, false, false},
    {"no wait", false, false, false},
    {"wait no", false, false, false},
    {"or rather", false, false, true},
    {"i meant", false, false, true},
    {"i mean", false, false, true},
    {"correction", false, false, false},
    {"actually", false, true, false},
};

static const char *kIntroducers[] = {
    "such as",
    "for example",
    "to pick up",
    "which are",
    "which were",
    "list of",
    "to bring",
    "to make",
    "to get",
    "to buy",
    "to grab",
    "to pick",
    "including",
    "namely",
    "include",
    "includes",
    "called",
    "wanted",
    "wants",
    "needs",
    "needed",
    "want",
    "need",
    "like",
    "are",
    "were",
    "was",
};

static const char *kOrdinals[] = {
    "first",     "second",      "third",      "fourth",     "fifth",       "sixth",      "seventh",    "eighth",
    "ninth",     "tenth",       "eleventh",   "twelfth",    "thirteenth",  "fourteenth", "fifteenth",  "sixteenth",
    "seventeenth", "eighteenth", "nineteenth", "twentieth",
};

static const char *kNumberWords[] = {
    "zero",     "one",      "two",      "three",     "four",     "five",    "six",     "seven",    "eight",    "nine",
    "ten",      "eleven",   "twelve",   "thirteen",  "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    "twenty",   "thirty",   "forty",    "fifty",     "sixty",    "seventy", "eighty",  "ninety",   "hundred",  "thousand",
};

static bool IsWordChar(unsigned char c) {
    return std::isalnum(c) || c == '\'';
}

static std::string Lower(std::string text) {
    for (char &c : text) {
        if (c >= 'A' && c <= 'Z') {
            c = (char)(c - 'A' + 'a');
        }
    }
    return text;
}

static std::string Trim(const std::string &text) {
    size_t begin = 0;
    while (begin < text.size() && std::isspace((unsigned char)text[begin])) {
        begin += 1;
    }
    size_t end = text.size();
    while (end > begin && std::isspace((unsigned char)text[end - 1])) {
        end -= 1;
    }
    return text.substr(begin, end - begin);
}

static void CollapseSpaces(std::string &text) {
    std::string out;
    bool pending = false;
    for (char c : text) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            pending = !out.empty();
            continue;
        }
        if (pending) {
            out.push_back(' ');
        }
        pending = false;
        out.push_back(c);
    }
    text = Trim(out);
}

static std::string Normalize(std::string text) {
    std::string out;
    for (size_t i = 0; i < text.size();) {
        unsigned char c = (unsigned char)text[i];
        if (c == 0xE2 && i + 2 < text.size()) {
            unsigned char b = (unsigned char)text[i + 1];
            unsigned char d = (unsigned char)text[i + 2];
            if (b == 0x80 && (d == 0x98 || d == 0x99)) {
                out.push_back('\'');
                i += 3;
                continue;
            }
            if (b == 0x80 && (d == 0x93 || d == 0x94 || d == 0x90)) {
                out.push_back(',');
                i += 3;
                continue;
            }
        }
        if (c != '\r') {
            out.push_back((char)c);
        }
        i += 1;
    }
    CollapseSpaces(out);
    return out;
}

static bool IsFiller(const std::string &word) {
    const std::string lower = Lower(word);
    return lower == "um" || lower == "uh" || lower == "erm" || lower == "hmm" || lower == "ah" || lower == "eh";
}

static std::string RemoveFillers(const std::string &text) {
    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        if (IsWordChar((unsigned char)text[i])) {
            size_t j = i;
            while (j < text.size() && IsWordChar((unsigned char)text[j])) {
                j += 1;
            }
            if (!IsFiller(text.substr(i, j - i))) {
                out.append(text, i, j - i);
            } else if (j < text.size() && text[j] == ',') {
                j += 1;
            }
            i = j;
            continue;
        }
        out.push_back(text[i]);
        i += 1;
    }
    CollapseSpaces(out);
    std::string cleaned;
    for (size_t k = 0; k < out.size(); ++k) {
        if (out[k] == ' ' && k + 1 < out.size() && (out[k + 1] == ',' || out[k + 1] == '.' || out[k + 1] == '!' || out[k + 1] == '?')) {
            continue;
        }
        cleaned.push_back(out[k]);
        if ((out[k] == ',' || out[k] == '!' || out[k] == '?' || out[k] == ':') && k + 1 < out.size() &&
            std::isalnum((unsigned char)out[k + 1])) {
            cleaned.push_back(' ');
        }
        if (out[k] == '.' && k + 1 < out.size() && std::isalnum((unsigned char)out[k + 1])) {
            const bool decimal = k > 0 && std::isdigit((unsigned char)out[k - 1]) && std::isdigit((unsigned char)out[k + 1]);
            if (!decimal) {
                cleaned.push_back(' ');
            }
        }
    }
    CollapseSpaces(cleaned);
    return cleaned;
}

static std::vector<std::string> Words(const std::string &text) {
    std::vector<std::string> words;
    std::string current;
    for (size_t i = 0; i <= text.size(); ++i) {
        const unsigned char c = i < text.size() ? (unsigned char)text[i] : ' ';
        if (IsWordChar(c)) {
            current.push_back((char)c);
        } else if (!current.empty()) {
            words.push_back(current);
            current.clear();
        }
    }
    return words;
}

static std::string JoinWords(const std::vector<std::string> &words, size_t begin, size_t end) {
    std::string text;
    for (size_t i = begin; i < end && i < words.size(); ++i) {
        if (!text.empty()) {
            text.push_back(' ');
        }
        text += words[i];
    }
    return text;
}

static bool InList(const char *const *list, const std::string &word) {
    const std::string lower = Lower(word);
    for (size_t i = 0; list[i] != nullptr; ++i) {
        if (lower == list[i]) {
            return true;
        }
    }
    return false;
}

static bool IsClauseVerb(const std::string &word) {
    static const char *verbs[] = {
        "am", "is", "are", "was", "were", "be", "been", "being",
        "go", "goes", "went", "going", "gone",
        "come", "comes", "came", "coming",
        "eat", "eats", "ate", "eating",
        "buy", "buys", "bought", "buying",
        "want", "wants", "wanted", "wanting",
        "make", "makes", "made", "making",
        "have", "has", "had", "having",
        "do", "does", "did", "doing",
        "say", "says", "said", "saying",
        "think", "thinks", "thought", "thinking",
        "walk", "walks", "walked", "walking",
        "run", "runs", "ran", "running",
        "take", "takes", "took", "taking",
        "see", "sees", "saw", "seeing",
        "know", "knows", "knew", "knowing",
        "need", "needs", "needed",
        "like", "likes", "liked",
        "call", "calls", "called", "calling",
        "tell", "tells", "told", "telling",
        "sleep", "sleeps", "slept", "sleeping",
        "leave", "leaves", "left", "leaving",
        "get", "gets", "got", "getting",
        "grab", "grabs", "grabbed",
        "pick", "picks", "picked",
        "cook", "cooks", "cooked", "cooking",
        "sit", "sits", "sat", "sitting",
        "agree", "agrees", "agreed",
        nullptr,
    };
    return InList(verbs, word);
}

static bool IsNumberToken(const std::string &word) {
    const std::string lower = Lower(word);
    for (const char *number : kNumberWords) {
        if (lower == number) {
            return true;
        }
    }
    if (lower.empty()) {
        return false;
    }
    for (char c : lower) {
        if (!std::isdigit((unsigned char)c)) {
            return false;
        }
    }
    return true;
}

static bool MatchAt(const std::string &lowered, size_t pos, const char *phrase) {
    const size_t length = std::strlen(phrase);
    if (pos + length > lowered.size() || lowered.compare(pos, length, phrase) != 0) {
        return false;
    }
    if (pos > 0 && IsWordChar((unsigned char)lowered[pos - 1])) {
        return false;
    }
    // A phrase that already ends on a space has its boundary. "number one" must match.
    if (length > 0 && IsWordChar((unsigned char)phrase[length - 1]) && pos + length < lowered.size() &&
        IsWordChar((unsigned char)lowered[pos + length])) {
        return false;
    }
    return true;
}

static bool PunctBefore(const std::string &text, size_t pos) {
    while (pos > 0 && text[pos - 1] == ' ') {
        pos -= 1;
    }
    if (pos == 0) {
        return true;
    }
    const char c = text[pos - 1];
    return c == ',' || c == ';' || c == ':' || c == '-' || c == '.' || c == '!' || c == '?';
}

static std::string PreviousWord(const std::string &text, size_t pos) {
    while (pos > 0 && (text[pos - 1] == ' ' || text[pos - 1] == ',' || text[pos - 1] == '-' || text[pos - 1] == ':')) {
        pos -= 1;
    }
    size_t end = pos;
    while (pos > 0 && IsWordChar((unsigned char)text[pos - 1])) {
        pos -= 1;
    }
    return Lower(text.substr(pos, end - pos));
}

struct Hit {
    bool found = false;
    size_t pos = 0;
    size_t len = 0;
    bool retract = false;
    bool soft = false;
};

static Hit FindMarker(const std::string &lowered, size_t from, bool allowAtStart) {
    Hit best;
    for (size_t pos = from; pos < lowered.size(); ++pos) {
        for (const CorrectionMarker &marker : kMarkers) {
            if (!MatchAt(lowered, pos, marker.phrase)) {
                continue;
            }
            if (!allowAtStart && pos == 0) {
                continue;
            }
            const std::string previous = PreviousWord(lowered, pos);
            if (previous == "what" || previous == "which") {
                continue;
            }
            if (!marker.loose && !PunctBefore(lowered, pos)) {
                continue;
            }
            if (!best.found || pos < best.pos || (pos == best.pos && std::strlen(marker.phrase) > best.len)) {
                best.found = true;
                best.pos = pos;
                best.len = std::strlen(marker.phrase);
                best.retract = marker.retract;
                best.soft = marker.soft;
            }
        }
        if (best.found && best.pos == pos) {
            break;
        }
    }
    return best;
}

static std::string StripEdgePunct(std::string text) {
    while (!text.empty() && (text.front() == ',' || text.front() == ':' || text.front() == '-' || text.front() == ' ')) {
        text.erase(text.begin());
    }
    return Trim(text);
}

static bool IsFullRestatement(const std::vector<std::string> &words) {
    if (words.empty()) {
        return false;
    }
    const std::string first = Lower(words[0]);
    static const char *starters[] = {
        "i", "we", "he", "she", "they", "it", "this", "that", "there", "let's", "lets", "please", "because", nullptr,
    };
    if (InList(starters, first)) {
        return true;
    }
    return first.rfind("i'", 0) == 0 || first.rfind("we'", 0) == 0 || first.rfind("they'", 0) == 0 ||
           first.rfind("it'", 0) == 0 || first.rfind("that'", 0) == 0 || first.rfind("there'", 0) == 0;
}

// A short correction edits the previous phrase in place. A full restatement replaces it.
static std::string MergeCorrection(const std::string &base, const std::string &replacement) {
    const std::string left = Trim(base);
    const std::string right = Trim(replacement);
    if (left.empty()) {
        return right;
    }
    if (right.empty()) {
        return left;
    }
    std::vector<std::string> baseWords = Words(left);
    const std::vector<std::string> newWords = Words(right);
    if (baseWords.empty() || newWords.empty()) {
        return right;
    }
    if (IsFullRestatement(newWords)) {
        return right;
    }
    if (newWords.size() == 1 && IsNumberToken(newWords[0])) {
        for (int i = (int)baseWords.size() - 1; i >= 0; --i) {
            if (IsNumberToken(baseWords[i])) {
                baseWords[i] = newWords[0];
                return JoinWords(baseWords, 0, baseWords.size());
            }
        }
    }
    if (IsNumberToken(newWords[0])) {
        for (int i = (int)baseWords.size() - 1; i >= 0; --i) {
            if (IsNumberToken(baseWords[i])) {
                baseWords.resize((size_t)i);
                baseWords.insert(baseWords.end(), newWords.begin(), newWords.end());
                return JoinWords(baseWords, 0, baseWords.size());
            }
        }
    }
    size_t shared = 0;
    while (shared < newWords.size() && shared < baseWords.size() &&
           Lower(newWords[newWords.size() - 1 - shared]) == Lower(baseWords[baseWords.size() - 1 - shared])) {
        shared += 1;
    }
    if (shared >= 1 && shared < newWords.size() && baseWords.size() >= newWords.size()) {
        const size_t prefix = newWords.size() - shared;
        const size_t keep = baseWords.size() - shared - prefix;
        std::vector<std::string> merged(baseWords.begin(), baseWords.begin() + keep);
        merged.insert(merged.end(), newWords.begin(), newWords.end());
        return JoinWords(merged, 0, merged.size());
    }
    if (newWords.size() < baseWords.size()) {
        std::vector<std::string> merged(baseWords.begin(), baseWords.end() - newWords.size());
        merged.insert(merged.end(), newWords.begin(), newWords.end());
        return JoinWords(merged, 0, merged.size());
    }
    return right;
}

struct Lead {
    bool marker = false;
    bool retract = false;
    bool softOnly = true;
    std::string rest;
};

static Lead StripLeading(std::string text) {
    Lead lead;
    lead.rest = Trim(text);
    for (int guard = 0; guard < 6; ++guard) {
        const Hit hit = FindMarker(Lower(lead.rest), 0, true);
        if (!hit.found || hit.pos != 0) {
            break;
        }
        lead.marker = true;
        lead.retract = lead.retract || hit.retract;
        lead.softOnly = lead.softOnly && hit.soft;
        lead.rest = StripEdgePunct(lead.rest.substr(hit.len));
    }
    return lead;
}

static std::string ApplyInline(std::string clause) {
    for (int guard = 0; guard < 6; ++guard) {
        const std::string lowered = Lower(clause);
        const Hit hit = FindMarker(lowered, 0, false);
        if (!hit.found) {
            break;
        }
        std::string left = Trim(clause.substr(0, hit.pos));
        while (!left.empty() && (left.back() == ',' || left.back() == '-' || left.back() == ':' || left.back() == ' ')) {
            left.pop_back();
        }
        left = Trim(left);
        std::string right = StripEdgePunct(clause.substr(hit.pos + hit.len));
        bool retract = hit.retract;
        bool softOnly = hit.soft;
        for (int inner = 0; inner < 6; ++inner) {
            const Hit next = FindMarker(Lower(right), 0, true);
            if (!next.found || next.pos != 0) {
                break;
            }
            retract = retract || next.retract;
            softOnly = softOnly && next.soft;
            right = StripEdgePunct(right.substr(next.len));
        }
        if (retract) {
            // "I mean, that's a mistake" is one clause. The cue in front of the
            // retract belongs to the sentence-level pass, which drops the previous sentence.
            const Lead cue = StripLeading(left);
            if (left.empty() || (cue.marker && cue.rest.empty())) {
                break;
            }
            clause = right;
            continue;
        }
        if (right.empty()) {
            clause = left.empty() ? clause : left;
            break;
        }
        const size_t comma = right.find(',');
        const std::string fragment = Trim(comma == std::string::npos ? right : right.substr(0, comma));
        const std::string suffix = comma == std::string::npos ? "" : Trim(right.substr(comma + 1));
        std::string merged = left.empty() && softOnly ? clause : MergeCorrection(left, fragment);
        if (!suffix.empty()) {
            if (!merged.empty()) {
                merged.push_back(' ');
            }
            merged += suffix;
        }
        clause = Trim(merged);
    }
    return Trim(clause);
}

struct Clause {
    std::string text;
    char punct = 0;
};

static bool IsDecimalPoint(const std::string &text, size_t index) {
    return text[index] == '.' && index > 0 && index + 1 < text.size() &&
           std::isdigit((unsigned char)text[index - 1]) && std::isdigit((unsigned char)text[index + 1]);
}

static std::vector<Clause> SplitClauses(const std::string &text) {
    std::vector<Clause> clauses;
    std::string current;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if ((c == '.' || c == '!' || c == '?') && !IsDecimalPoint(text, i)) {
            Clause clause;
            clause.text = Trim(current);
            clause.punct = c;
            if (!clause.text.empty()) {
                clauses.push_back(clause);
            }
            current.clear();
            continue;
        }
        current.push_back(c);
    }
    const std::string tail = Trim(current);
    if (!tail.empty()) {
        clauses.push_back({tail, 0});
    }
    return clauses;
}

static std::vector<Clause> ApplyCorrections(std::vector<Clause> clauses) {
    std::vector<Clause> kept;
    std::string shelved;
    char shelvedPunct = 0;
    bool shelvedRetract = false;
    bool haveShelved = false;

    auto takeBase = [&](std::string &base, char &punct) {
        if (haveShelved) {
            base = shelved;
            punct = shelvedPunct;
            haveShelved = false;
            shelved.clear();
            return true;
        }
        if (kept.empty()) {
            return false;
        }
        base = kept.back().text;
        punct = kept.back().punct;
        kept.pop_back();
        return true;
    };

    for (Clause clause : clauses) {
        clause.text = ApplyInline(clause.text);
        if (clause.text.empty()) {
            continue;
        }
        const Lead lead = StripLeading(clause.text);
        if (!lead.marker) {
            if (haveShelved && shelvedRetract) {
                haveShelved = false;
                kept.push_back(clause);
            } else if (haveShelved) {
                Clause merged;
                merged.text = MergeCorrection(shelved, clause.text);
                merged.punct = clause.punct != 0 ? clause.punct : '.';
                haveShelved = false;
                if (!merged.text.empty()) {
                    kept.push_back(merged);
                }
            } else {
                kept.push_back(clause);
            }
            continue;
        }

        if (lead.retract) {
            std::string ignored;
            char ignoredPunct = 0;
            takeBase(ignored, ignoredPunct);
            haveShelved = false;
            if (!lead.rest.empty()) {
                kept.push_back({lead.rest, clause.punct != 0 ? clause.punct : '.'});
            } else {
                shelved = ignored;
                shelvedPunct = ignoredPunct;
                shelvedRetract = true;
                haveShelved = !ignored.empty();
            }
            continue;
        }

        std::string base;
        char basePunct = 0;
        const bool haveBase = takeBase(base, basePunct);
        if (lead.rest.empty()) {
            if (haveBase) {
                shelved = base;
                shelvedPunct = basePunct;
                shelvedRetract = false;
                haveShelved = true;
            }
            continue;
        }
        if (!haveBase && lead.softOnly) {
            kept.push_back(clause);
            continue;
        }
        Clause merged;
        merged.text = MergeCorrection(base, lead.rest);
        merged.punct = clause.punct != 0 ? clause.punct : (basePunct != 0 ? basePunct : '.');
        if (!merged.text.empty()) {
            kept.push_back(merged);
        }
    }
    if (haveShelved && !shelvedRetract && !shelved.empty()) {
        kept.push_back({shelved, shelvedPunct});
    }
    return kept;
}

static std::string JoinClauses(const std::vector<Clause> &clauses) {
    std::string text;
    for (size_t i = 0; i < clauses.size(); ++i) {
        if (clauses[i].text.empty()) {
            continue;
        }
        if (!text.empty()) {
            text.push_back(' ');
        }
        text += clauses[i].text;
        char punct = clauses[i].punct;
        if (punct == 0 && i + 1 < clauses.size()) {
            punct = '.';
        }
        if (punct != 0 && (text.empty() || (text.back() != '.' && text.back() != '!' && text.back() != '?'))) {
            text.push_back(punct);
        }
    }
    return text;
}

static std::string CleanItem(std::string item) {
    item = Trim(item);
    const std::string lower = Lower(item);
    if (lower.rfind("and ", 0) == 0) {
        item = Trim(item.substr(4));
    } else if (lower.rfind("or ", 0) == 0) {
        item = Trim(item.substr(3));
    }
    while (!item.empty() && (item.back() == ',' || item.back() == ';' || item.back() == '.' || item.back() == ':' )) {
        item.pop_back();
    }
    return Trim(item);
}

static bool LooksLikeItem(const std::string &item) {
    const std::vector<std::string> words = Words(item);
    if (words.empty() || words.size() > 6) {
        return false;
    }
    for (const std::string &word : words) {
        if (IsClauseVerb(word)) {
            return false;
        }
    }
    return true;
}

static bool SentenceLike(const std::string &item) {
    const std::vector<std::string> words = Words(item);
    if (words.size() >= 3) {
        return true;
    }
    for (const std::string &word : words) {
        if (IsClauseVerb(word)) {
            return true;
        }
    }
    return false;
}

static std::string FinishItem(const std::string &item) {
    std::string text = CleanItem(item);
    if (text.empty()) {
        return text;
    }
    if (SentenceLike(text) && text.back() != '.' && text.back() != '!' && text.back() != '?') {
        text.push_back('.');
    }
    return text;
}

static std::vector<std::string> SplitListParts(const std::string &sentence) {
    std::vector<std::string> parts;
    std::string current;
    for (char c : sentence) {
        if (c == ',' || c == ';') {
            parts.push_back(Trim(current));
            current.clear();
        } else {
            current.push_back(c);
        }
    }
    parts.push_back(Trim(current));
    if (parts.size() >= 2) {
        const std::string last = parts.back();
        const std::string lower = Lower(last);
        if (lower.rfind("and ", 0) != 0 && lower.rfind("or ", 0) != 0) {
            const size_t andPos = lower.rfind(" and ");
            const size_t orPos = lower.rfind(" or ");
            size_t pos = std::string::npos;
            size_t width = 0;
            if (andPos != std::string::npos && (orPos == std::string::npos || andPos > orPos)) {
                pos = andPos;
                width = 5;
            } else if (orPos != std::string::npos) {
                pos = orPos;
                width = 4;
            }
            if (pos != std::string::npos && pos > 0 && pos + width < last.size()) {
                parts.pop_back();
                parts.push_back(Trim(last.substr(0, pos)));
                parts.push_back(Trim(last.substr(pos + 1)));
            }
        }
    }
    return parts;
}

static bool SplitIntroducer(const std::string &head, std::string &lead, std::string &item) {
    const std::string lower = Lower(head);
    size_t bestPos = std::string::npos;
    size_t bestLen = 0;
    for (const char *intro : kIntroducers) {
        const size_t length = std::strlen(intro);
        size_t from = 0;
        while (from < lower.size()) {
            const size_t found = lower.find(intro, from);
            if (found == std::string::npos) {
                break;
            }
            const bool left = found == 0 || !IsWordChar((unsigned char)lower[found - 1]);
            const bool right = found + length >= lower.size() || !IsWordChar((unsigned char)lower[found + length]);
            if (left && right && (bestPos == std::string::npos || found > bestPos || (found == bestPos && length > bestLen))) {
                bestPos = found;
                bestLen = length;
            }
            from = found + 1;
        }
    }
    if (bestPos == std::string::npos) {
        return false;
    }
    item = Trim(head.substr(bestPos + bestLen));
    lead = Trim(head.substr(0, bestPos + bestLen));
    return !item.empty() && !lead.empty();
}

static bool SplitCommaList(const std::string &sentence, std::string &lead, std::vector<std::string> &items) {
    const std::vector<std::string> parts = SplitListParts(sentence);
    if (parts.size() < 3) {
        return false;
    }
    std::vector<std::string> cleaned;
    for (const std::string &part : parts) {
        const std::string item = CleanItem(part);
        if (item.empty()) {
            return false;
        }
        cleaned.push_back(item);
    }
    for (size_t i = 1; i < cleaned.size(); ++i) {
        if (!LooksLikeItem(cleaned[i])) {
            return false;
        }
    }
    std::string introLead;
    std::string introItem;
    if (SplitIntroducer(parts[0], introLead, introItem) && LooksLikeItem(introItem)) {
        lead = introLead;
        items.clear();
        items.push_back(introItem);
        items.insert(items.end(), cleaned.begin() + 1, cleaned.end());
        return items.size() >= 3;
    }
    if (LooksLikeItem(cleaned[0])) {
        lead.clear();
        items = cleaned;
        return true;
    }
    size_t tailWords = 1;
    for (size_t i = 1; i < cleaned.size(); ++i) {
        tailWords = std::max(tailWords, Words(cleaned[i]).size());
    }
    if (tailWords > 3) {
        tailWords = 3;
    }
    const std::vector<std::string> headWords = Words(parts[0]);
    if (headWords.size() <= tailWords) {
        return false;
    }
    const std::string item = JoinWords(headWords, headWords.size() - tailWords, headWords.size());
    if (!LooksLikeItem(item)) {
        return false;
    }
    lead = JoinWords(headWords, 0, headWords.size() - tailWords);
    items.clear();
    items.push_back(item);
    items.insert(items.end(), cleaned.begin() + 1, cleaned.end());
    return !lead.empty();
}

static bool IsChainStop(const std::string &word) {
    static const char *stops[] = {
        "to", "the", "a", "an", "of", "for", "my", "your", "our", "some", "with", "from", "into", "on", "in", "at",
        "and", "or", "get", "gets", "got", "buy", "buys", "bought", "grab", "want", "wants", "wanted", "need", "needs",
        "needed", "like", "likes", "pick", "going", "go", "went", "have", "has", "had", "including", "called", "namely",
        nullptr,
    };
    return InList(stops, word) || IsClauseVerb(word);
}

// "apples bananas and oranges" has no commas, but it is still a spoken list.
static bool SplitAndChain(const std::string &sentence, std::string &lead, std::vector<std::string> &items) {
    const std::vector<std::string> words = Words(sentence);
    if (words.size() < 3) {
        return false;
    }
    int index = (int)words.size() - 1;
    if (IsChainStop(words[index])) {
        return false;
    }
    std::vector<std::string> reversed;
    reversed.push_back(words[index]);
    index -= 1;
    if (index < 0) {
        return false;
    }
    const std::string connector = Lower(words[index]);
    if (connector != "and" && connector != "or") {
        return false;
    }
    index -= 1;
    if (index < 0 || IsChainStop(words[index])) {
        return false;
    }
    reversed.push_back(words[index]);
    index -= 1;
    while (index >= 0) {
        const std::string connector = Lower(words[index]);
        if (connector == "and" || connector == "or") {
            if (index == 0 || IsChainStop(words[index - 1])) {
                break;
            }
            reversed.push_back(words[index - 1]);
            index -= 2;
            continue;
        }
        if (IsChainStop(words[index])) {
            break;
        }
        reversed.push_back(words[index]);
        index -= 1;
    }
    if (reversed.size() < 3) {
        return false;
    }
    items.assign(reversed.rbegin(), reversed.rend());
    lead = JoinWords(words, 0, (size_t)index + 1);
    return true;
}

static std::string RenderBullet(const std::string &lead, const std::vector<std::string> &items) {
    std::string out;
    if (!lead.empty()) {
        out += lead;
        const char last = out.back();
        if (last != ':' && last != '.' && last != '!' && last != '?') {
            out.push_back(':');
        }
        out.push_back('\n');
    }
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) {
            out.push_back('\n');
        }
        out += kBullet;
        out += FinishItem(items[i]);
    }
    return out;
}

struct Ordinal {
    int value = 0;
    size_t begin = 0;
    size_t content = 0;
};

static int NumberWordValue(const std::string &word) {
    const std::string lower = Lower(word);
    static const int kNumberValues[] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
        20, 30, 40, 50, 60, 70, 80, 90, 100, 1000,
    };
    for (size_t i = 0; i < sizeof(kNumberWords) / sizeof(kNumberWords[0]); ++i) {
        if (lower == kNumberWords[i]) {
            return kNumberValues[i];
        }
    }
    if (lower.empty()) {
        return -1;
    }
    for (char c : lower) {
        if (!std::isdigit((unsigned char)c)) {
            return -1;
        }
    }
    return std::atoi(lower.c_str());
}

static bool BlockedOrdinal(const std::string &previous) {
    static const char *blocked[] = {
        "the", "a", "an", "of", "my", "your", "our", "this", "that", "every", "very", "another", "each", "its", "his", "her",
        nullptr,
    };
    return InList(blocked, previous);
}

static std::vector<Ordinal> FindOrdinals(const std::string &text) {
    const std::string lower = Lower(text);
    std::vector<Ordinal> found;
    for (size_t pos = 0; pos < lower.size(); ++pos) {
        if (pos > 0 && IsWordChar((unsigned char)lower[pos - 1])) {
            continue;
        }
        Ordinal ordinal;
        size_t length = 0;
        if (MatchAt(lower, pos, "number ") || MatchAt(lower, pos, "no. ") || MatchAt(lower, pos, "no ")) {
            size_t cursor = pos;
            while (cursor < lower.size() && lower[cursor] != ' ') {
                cursor += 1;
            }
            while (cursor < lower.size() && lower[cursor] == ' ') {
                cursor += 1;
            }
            size_t wordEnd = cursor;
            while (wordEnd < lower.size() && IsWordChar((unsigned char)lower[wordEnd])) {
                wordEnd += 1;
            }
            const int value = NumberWordValue(lower.substr(cursor, wordEnd - cursor));
            if (value > 0 && !BlockedOrdinal(PreviousWord(lower, pos))) {
                ordinal.value = value;
                length = wordEnd - pos;
            }
        }
        if (length == 0) {
            for (size_t i = 0; i < sizeof(kOrdinals) / sizeof(kOrdinals[0]); ++i) {
                if (MatchAt(lower, pos, kOrdinals[i]) && !BlockedOrdinal(PreviousWord(lower, pos))) {
                    ordinal.value = (int)i + 1;
                    length = std::strlen(kOrdinals[i]);
                    break;
                }
            }
        }
        if (length == 0) {
            continue;
        }
        size_t content = pos + length;
        if (content < text.size() && (text[content] == ',' || text[content] == ':' || text[content] == '-' || text[content] == '.' || text[content] == ')')) {
            content += 1;
        }
        while (content < text.size() && text[content] == ' ') {
            content += 1;
        }
        if (content >= text.size() || !IsWordChar((unsigned char)text[content])) {
            continue;
        }
        ordinal.begin = pos;
        ordinal.content = content;
        found.push_back(ordinal);
        pos = content - 1;
    }
    return found;
}

struct Numbered {
    std::string lead;
    std::vector<Ordinal> marks;
    std::vector<std::string> items;
    std::string tail;
};

static bool ParseNumbered(const std::string &text, Numbered &list) {
    const std::vector<Ordinal> found = FindOrdinals(text);
    size_t bestAt = 0;
    size_t bestLen = 0;
    for (size_t i = 0; i < found.size(); ++i) {
        size_t j = i;
        while (j + 1 < found.size() && found[j + 1].value == found[j].value + 1) {
            j += 1;
        }
        if (j > i && (j - i + 1) > bestLen) {
            bestAt = i;
            bestLen = j - i + 1;
        }
    }
    if (bestLen < 2) {
        return false;
    }
    list.marks.assign(found.begin() + bestAt, found.begin() + bestAt + bestLen);
    list.lead = Trim(text.substr(0, list.marks.front().begin));
    while (!list.lead.empty() && (list.lead.back() == ',' || list.lead.back() == ':' || list.lead.back() == '-')) {
        list.lead.pop_back();
        list.lead = Trim(list.lead);
    }
    list.items.clear();
    for (size_t i = 0; i < list.marks.size(); ++i) {
        size_t end = i + 1 < list.marks.size() ? list.marks[i + 1].begin : text.size();
        if (i + 1 == list.marks.size()) {
            for (size_t cursor = list.marks[i].content; cursor < text.size(); ++cursor) {
                if ((text[cursor] == '.' || text[cursor] == '!' || text[cursor] == '?') && !IsDecimalPoint(text, cursor)) {
                    end = cursor;
                    list.tail = Trim(text.substr(cursor + 1));
                    break;
                }
            }
        }
        std::string item = CleanItem(text.substr(list.marks[i].content, end - list.marks[i].content));
        if (item.empty() || Words(item).size() > 40) {
            return false;
        }
        list.items.push_back(item);
    }
    return list.items.size() >= 2;
}

static std::string RenderNumbered(const Numbered &list) {
    std::string out;
    if (!list.lead.empty()) {
        out += list.lead;
        const char last = out.back();
        if (last != ':' && last != '.' && last != '!' && last != '?') {
            out.push_back(':');
        }
        out.push_back('\n');
    }
    for (size_t i = 0; i < list.items.size(); ++i) {
        if (i > 0) {
            out.push_back('\n');
        }
        out += std::to_string(list.marks[i].value);
        out += ". ";
        out += FinishItem(list.items[i]);
    }
    return out;
}

static std::string FormatSentence(const std::string &sentence, char punct) {
    std::string lead;
    std::vector<std::string> items;
    if (SplitCommaList(sentence, lead, items) || SplitAndChain(sentence, lead, items)) {
        return RenderBullet(lead, items);
    }
    std::string prose = Trim(sentence);
    if (punct != 0 && (prose.empty() || (prose.back() != '.' && prose.back() != '!' && prose.back() != '?'))) {
        prose.push_back(punct);
    }
    return prose;
}

static std::string FormatLists(const std::string &text) {
    Numbered numbered;
    if (ParseNumbered(text, numbered)) {
        std::string out = RenderNumbered(numbered);
        if (!numbered.tail.empty()) {
            if (!out.empty()) {
                out.push_back('\n');
            }
            out += FormatLists(numbered.tail);
        }
        return out;
    }
    const std::vector<Clause> sentences = SplitClauses(text);
    if (sentences.empty()) {
        return text;
    }
    std::string out;
    for (const Clause &sentence : sentences) {
        const std::string part = FormatSentence(sentence.text, sentence.punct);
        if (part.empty()) {
            continue;
        }
        if (!out.empty()) {
            if (out.find('\n') != std::string::npos || part.find('\n') != std::string::npos) {
                if (out.back() != '\n') {
                    out.push_back('\n');
                }
            } else {
                out.push_back(' ');
            }
        }
        out += part;
    }
    return out;
}

static void CapitalizeLine(std::string &line) {
    size_t index = 0;
    const std::string bullet = kBullet;
    if (line.compare(0, bullet.size(), bullet) == 0) {
        index = bullet.size();
    } else {
        size_t cursor = 0;
        while (cursor < line.size() && std::isdigit((unsigned char)line[cursor])) {
            cursor += 1;
        }
        if (cursor > 0 && cursor + 1 < line.size() && line[cursor] == '.' && line[cursor + 1] == ' ') {
            index = cursor + 2;
        }
    }
    bool cap = true;
    for (size_t i = index; i < line.size(); ++i) {
        unsigned char c = (unsigned char)line[i];
        if (c == '.' || c == '!' || c == '?') {
            cap = true;
            continue;
        }
        if (std::isalpha(c)) {
            if (cap && c >= 'a' && c <= 'z') {
                line[i] = (char)(c - 'a' + 'A');
            }
            cap = false;
        } else if (c != ' ' && c != '\t' && c != '"' && c != '\'' && c != '(' ) {
            cap = false;
        }
    }
}

static void CapitalizeI(std::string &text) {
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] != 'i' && text[i] != 'I') {
            continue;
        }
        const bool start = i == 0 || !IsWordChar((unsigned char)text[i - 1]);
        if (!start) {
            continue;
        }
        const size_t next = i + 1;
        const bool alone = next >= text.size() || !std::isalpha((unsigned char)text[next]);
        const bool contraction = next < text.size() && text[next] == '\'';
        if (alone || contraction) {
            text[i] = 'I';
        }
    }
}

static std::string Polish(std::string text) {
    text = Trim(text);
    if (text.empty()) {
        return text;
    }
    std::string out;
    std::string line;
    auto flush = [&]() {
        CapitalizeLine(line);
        out += line;
    };
    for (char c : text) {
        if (c == '\n') {
            flush();
            out.push_back('\n');
            line.clear();
        } else {
            line.push_back(c);
        }
    }
    flush();
    CapitalizeI(out);
    if (out.find('\n') == std::string::npos) {
        const char last = out.back();
        if (last != '.' && last != '!' && last != '?') {
            out.push_back('.');
        }
    }
    return out;
}

static std::string FormatDictationString(std::string text) {
    text = RemoveFillers(Normalize(text));
    if (text.empty()) {
        return text;
    }
    text = JoinClauses(ApplyCorrections(SplitClauses(text)));
    text = FormatLists(text);
    return Polish(text);
}

NSString *FormatDictation(NSString *text) {
    if (text.length == 0) {
        return text ?: @"";
    }
    const char *utf8 = text.UTF8String;
    if (utf8 == nullptr) {
        return text;
    }
    const std::string formatted = FormatDictationString(utf8);
    if (formatted.empty()) {
        return @"";
    }
    NSString *result = [NSString stringWithUTF8String:formatted.c_str()];
    return result != nil ? result : text;
}

int DictationFormatSelfTest(void) {
    int failures = 0;
    auto expect = [&](NSString *input, NSString *want, const char *message) {
        NSString *got = FormatDictation(input);
        if (![got isEqualToString:want]) {
            std::fprintf(stderr, "FAIL %s\n  got:  %s\n  want: %s\n", message, got.UTF8String, want.UTF8String);
            failures += 1;
        }
    };

    expect(@"going to the grocery store to get apples, bananas, and oranges",
           @"Going to the grocery store to get:\n• Apples\n• Bananas\n• Oranges",
           "comma list becomes bullets");
    expect(@"apples, bananas, and oranges",
           @"• Apples\n• Bananas\n• Oranges",
           "bare list becomes bullets");
    expect(@"apples bananas and oranges",
           @"• Apples\n• Bananas\n• Oranges",
           "spoken list without commas becomes bullets");
    expect(@"red apples, yellow bananas and green oranges",
           @"• Red apples\n• Yellow bananas\n• Green oranges",
           "missing oxford comma still lists");
    expect(@"I like red apples, yellow bananas, and oranges",
           @"I like:\n• Red apples\n• Yellow bananas\n• Oranges",
           "like introduces a bullet list");
    expect(@"I went home, ate dinner, and went to bed",
           @"I went home, ate dinner, and went to bed.",
           "a series of actions stays a sentence");
    expect(@"What I mean is we should leave",
           @"What I mean is we should leave.",
           "what I mean is not a correction");
    expect(@"this is a normal sentence",
           @"This is a normal sentence.",
           "prose is capitalized and closed");
    expect(@"um I want uh three apples",
           @"I want three apples.",
           "fillers are dropped");
    expect(@"I want to get three apples. I mean, that's a mistake. I made five apples.",
           @"I made five apples.",
           "a restatement replaces the mistake");
    expect(@"I want to get three apples. I mean five.",
           @"I want to get five apples.",
           "a corrected number replaces the earlier number");
    expect(@"I want to get three, I mean five, apples.",
           @"I want to get five apples.",
           "an inline correction keeps the surrounding words");
    expect(@"I want to get three apples, I mean five apples.",
           @"I want to get five apples.",
           "a corrected phrase replaces the parallel phrase");
    expect(@"I want bad text. Scratch that. Hello there.",
           @"Hello there.",
           "scratch that drops the previous sentence");
    expect(@"Actually, I went home.",
           @"Actually, I went home.",
           "actually at the start stays");
    expect(@"I actually went home",
           @"I actually went home.",
           "actually inside a sentence is not a correction");
    expect(@"The correction was small",
           @"The correction was small.",
           "correction inside a sentence is not a command");
    expect(@"I want three apples. Actually, five apples.",
           @"I want five apples.",
           "actually corrects the previous phrase");
    expect(@"First, preheat the oven. Second, mix the flour. Third, bake for twenty minutes.",
           @"1. Preheat the oven.\n2. Mix the flour.\n3. Bake for twenty minutes.",
           "first second third becomes a numbered list");
    expect(@"Number one apples. Number two bananas. Number three oranges.",
           @"1. Apples\n2. Bananas\n3. Oranges",
           "number one becomes a numbered list");
    expect(@"Grocery list. First, apples. Second, bananas. Third, oranges. That is all.",
           @"Grocery list.\n1. Apples\n2. Bananas\n3. Oranges\nThat is all.",
           "a numbered list keeps the surrounding sentences");
    expect(@"I want apples, bananas, and pears. I mean oranges.",
           @"I want:\n• Apples\n• Bananas\n• Oranges",
           "a corrected list item is formatted as a list");

    if (failures != 0) {
        std::fprintf(stderr, "dictation format self-test: %d failed\n", failures);
        return 1;
    }
    std::printf("dictation format self-test ok\n");
    return 0;
}

#ifdef DICTATION_FORMAT_MAIN
int main(void) {
    @autoreleasepool {
        return DictationFormatSelfTest();
    }
}
#endif

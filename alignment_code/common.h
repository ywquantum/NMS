const std::vector<std::string> CLASS_NAMES = {
    "Mark_5x", "Mark_10x", "Mark_20x",
    "Mark_L1", "Mark_L2", "Mark_L3", "Mark_L4", "Mark_L5",
    "Mark_L6", "Mark_L7", "Mark_L8", "Mark_L9"
};
const std::vector<std::vector<unsigned int>> COLORS = {
    {0, 114, 189},   {217, 83, 25},   {237, 177, 32},  {126, 47, 142},  {119, 172, 48},  {77, 190, 238},
    {162, 20, 47},   {76, 76, 76},    {153, 153, 153}, {255, 0, 0},     {255, 128, 0},   {191, 191, 0} };


//new add start
struct MarkSubConfig {
    std::string name;           //eg. "L1", "L2"
    int class_id;               // expect class_id
    int expected_count;         // expect num
};

struct MarkTypeConfig {
    std::string mark_type;      // "1", "2", "3", "4"
    int anchor_class_id;        
    int quad_class_id;          
    std::vector<MarkSubConfig> submarks;
    std::vector<std::tuple<int, int, float>> symmetric_pairs;  
    float anchor_weight;
    float quad_weight;
};



inline const std::vector<MarkTypeConfig>& getMARK_TYPE_CONFIGS() {
    static const std::vector<MarkTypeConfig> instance = {
        // Mark "1": 5XL1 45-degree crosses
        {"1", 3, -1,
         {{"L1",3,5},{"L3",5,2},{"L4",6,2},{"L5",7,2},{"L6",8,2},{"L7",9,2},{"L8",10,2}},
         {{5,6,0.95f},{7,8,0.90f},{9,10,0.85f}}, 1.0f, 1.0f},

         // Mark "2": 5 L1 crosses + 4 L2 corners
         {"2", 3, 4,
          {{"L1",3,5},{"L2",4,4},{"L3",5,2},{"L4",6,2},{"L5",7,2},{"L6",8,2},{"L7",9,2},{"L8",10,2}},
          {{5,6,0.95f},{7,8,0.90f},{9,10,0.85f}}, 1.0f, 1.0f},

          // Mark "3": 5XL1 cross shape + 4XL2 corner pieces
          {"3", 3, 4,
           {{"L1",3,5},{"L2",4,4},{"L3",5,2},{"L4",6,2},{"L5",7,2},{"L6",8,2},{"L7",9,2},{"L8",10,2}},
           {{5,6,0.95f},{7,8,0.90f},{9,10,0.85f}}, 1.0f, 1.0f},

           // Mark "4": 5XL9 45-degree angled cross
           {"4", 11, -1,
            {{"L9",11,5},{"L3",5,2},{"L4",6,2},{"L5",7,2},{"L6",8,2},{"L7",9,2},{"L8",10,2}},
            {{5,6,0.95f},{7,8,0.90f},{9,10,0.85f}}, 1.0f, 1.0f}
    };
    return instance;
}


inline const MarkTypeConfig* getMarkConfig(const std::string& mark_type) {
    for (const auto& cfg : getMARK_TYPE_CONFIGS()) {
        if (cfg.mark_type == mark_type) {
            return &cfg;
        }
    }
    return nullptr;
}

//new add end
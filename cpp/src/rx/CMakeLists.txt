# RX 评分实现供正确性测试和普通回放使用。
add_library(hyperad_rx STATIC EXCLUDE_FROM_ALL rx_threshold_scorer.cpp)
add_library(HyperAD::RX ALIAS hyperad_rx)
target_link_libraries(hyperad_rx PUBLIC HyperAD::Headers HyperAD::Native)

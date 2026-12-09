# RX 测试和回放共享的合成数据。
add_library(hyperad_rx_fixture STATIC EXCLUDE_FROM_ALL synthetic_rx_scan.cpp)
add_library(HyperAD::RxFixture ALIAS hyperad_rx_fixture)
target_link_libraries(
    hyperad_rx_fixture
    PUBLIC HyperAD::Headers HyperAD::Native
)

#include "Seq2SeqModel.h"
#undef slots  
#include <torch/torch.h>
#include <torch/script.h>
#include <ATen/core/List.h>
#define slots Q_SLOTS
#include <sstream>

Seq2SeqModel::Seq2SeqModel()
{}

Seq2SeqModel::~Seq2SeqModel()
{}

Seq2SeqModel::Seq2SeqModel(const std::string& model_path, const Vocab& src_vocab, const Vocab& tar_vocab)
    : m_src_vocab(src_vocab),
    m_tar_vocab(tar_vocab),
    m_device(torch::cuda::is_available()
        ? torch::Device(torch::kCUDA, 0)  // 显式构造 CUDA 设备
        : torch::Device(torch::kCPU)) {    // 显式构造 CPU 设备
    try {
        m_model = torch::jit::load(model_path);
        m_model.to(m_device);
        std::cout << "Model loaded on device: " << m_device << std::endl;
    }
    catch (const c10::Error& e) {
        throw std::runtime_error("Failed to load model: " + std::string(e.what()));
    }
}

torch::Tensor Seq2SeqModel::preprocess_input(const std::string& src_sentence, int num_steps) {
    // 分词并转换为索引
    std::istringstream iss(src_sentence);
    std::vector<std::string> tokens;
    std::string token;
    while (iss >> token) {
        tokens.push_back(token);
    }
    tokens.push_back("<eos>");

    // 填充/截断
    std::vector<int> indices;
    for (const auto& t : tokens) {
        indices.push_back(m_src_vocab[t]);
    }
    while (indices.size() < num_steps) {
        indices.push_back(m_src_vocab["<pad>"]);
    }
    if (indices.size() > num_steps) {
        indices.resize(num_steps);
    }

    return torch::tensor(indices, torch::kLong).unsqueeze(0).to(m_device);
}

std::string Seq2SeqModel::predict(const std::string& src_sentence, int num_steps) {
    m_model.eval();
    torch::NoGradGuard no_grad;

    // 1. 预处理输入
    torch::Tensor enc_input = preprocess_input(src_sentence, num_steps);

    // 2. 编码器前向传播并提取元组
    torch::jit::Module encoder = m_model.attr("encoder").toModule();
    std::vector<c10::IValue> enc_inputs;
    enc_inputs.push_back(enc_input);  // 确保与Python模型的forward参数匹配
    auto enc_output_tuple = encoder.forward(enc_inputs).toTuple();
    torch::Tensor enc_output = enc_output_tuple->elements()[0].toTensor();
    torch::Tensor enc_state = enc_output_tuple->elements()[1].toTensor();

    // 3. 构造(output, state) 元组
    auto enc_outputs_tuple = c10::ivalue::Tuple::create({ enc_output, enc_state });

    // 4. 初始化解码器状态（使用 GenericList）
    torch::jit::Module decoder = m_model.attr("decoder").toModule();
    //auto dec_state_inputs = c10::impl::GenericList(c10::AnyType::get());  // 正确构造 GenericList
    //dec_state_inputs.push_back(enc_outputs_tuple);  // 添加元组到列表
    auto dec_state = decoder.run_method("init_state", enc_outputs_tuple);

    // 5. 逐步生成翻译结果
    int bos_token = m_tar_vocab["<bos>"];
    torch::Tensor dec_input = torch::tensor({ {bos_token} }, torch::kLong).to(m_device);
    std::vector<int> output_seq;

    for (int i = 0; i < num_steps; ++i) {
        std::vector<c10::IValue> decoder_inputs{ dec_input, dec_state };
        auto decoder_output = decoder.forward(decoder_inputs).toTuple();
        torch::Tensor Y = decoder_output->elements()[0].toTensor();
        dec_input = Y.argmax(2).detach();
        int pred = dec_input.item<int>();

        if (pred == m_tar_vocab["<eos>"]) break;
        output_seq.push_back(pred);
    }

    // 6. 转换为文本
    std::string translation;
    //std::string test_token = m_tar_vocab.to_tokens(80); // 假设索引为 1
    //std::cout << u8"Test token: " << test_token << std::endl;
    for (int idx : output_seq) {
        translation += m_tar_vocab.to_tokens(idx) + " ";
    }
    if (!translation.empty()) translation.pop_back();
    return translation;
}
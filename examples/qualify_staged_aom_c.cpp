// Qualification host using only the public DAG-ML and Methods C ABIs.
#include "dag_ml.h"
#include "n4m/n4m.h"

#include <cereal/external/rapidjson/document.h>
#include <cereal/external/rapidjson/stringbuffer.h>
#include <cereal/external/rapidjson/writer.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rapidjson;

static std::string read(const char* path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error(std::string("Cannot open ") + path);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

static Document parse(const std::string& data) {
    Document value;
    value.Parse<kParseFullPrecisionFlag>(data.data(), data.size());
    if (value.HasParseError()) throw std::runtime_error("Invalid staged selection JSON");
    return value;
}

static std::string encode(const Value& value) {
    StringBuffer buffer;
    Writer<StringBuffer> writer(buffer);
    value.Accept(writer);
    return {buffer.GetString(), buffer.GetSize()};
}

static void check(n4m_status_t status, n4m_context_t* ctx = nullptr) {
    if (status != N4M_OK) {
        throw std::runtime_error("Methods status " + std::to_string(status) + " " +
                                 (ctx ? n4m_context_last_error(ctx) : ""));
    }
}

static n4m_matrix_view_t matrix(std::vector<double>& data, size_t rows, size_t cols) {
    n4m_matrix_view_t view{};
    check(n4m_matrix_view_init_rowmajor(&view, data.data(), rows, cols, N4M_DTYPE_F64));
    return view;
}

static DagMlBytesView bytes(const std::string& value) {
    return {reinterpret_cast<const uint8_t*>(value.data()), value.size()};
}

struct Controller {
    Document calibration = parse(read(std::getenv("AOM_CALIBRATION")));
    n4m_context_t* ctx = nullptr;
    std::unique_ptr<n4m_estimator_t, decltype(&n4m_estimator_destroy)>
        model{nullptr, n4m_estimator_destroy};
    std::string reply;
    std::string scope;
    std::vector<double> x, y;
    std::vector<int64_t> fold_ids;
    int64_t cv = 0;
    size_t width = 0;

    Controller() { check(n4m_context_create(&ctx)); }
    ~Controller() { model.reset(); n4m_context_destroy(ctx); }

    void plan(const Value& fold_set) {
        const auto& ids = calibration["calibration_ids"];
        std::map<std::string, SizeType> source;
        for (SizeType i = 0; i < ids.Size(); ++i) source.emplace(ids[i].GetString(), i);
        const auto& folds = fold_set["folds"];
        cv = folds.Size();
        std::map<std::string, int64_t> validation;
        for (SizeType fold = 0; fold < folds.Size(); ++fold) {
            for (const auto& id : folds[fold]["validation_sample_ids"].GetArray()) {
                validation.emplace(id.GetString(), fold);
            }
        }
        const auto& samples = fold_set["sample_ids"];
        if (samples.Size() != ids.Size() || source.size() != ids.Size()) {
            throw std::runtime_error("Mismatched calibration identities");
        }
        for (const auto& id : samples.GetArray()) {
            const auto row = source.at(id.GetString());
            const auto& values = calibration["x"][row];
            width = values.Size();
            for (const auto& value : values.GetArray()) x.push_back(value.GetDouble());
            y.push_back(calibration["y"][row].GetDouble());
            fold_ids.push_back(validation.at(id.GetString()));
        }
    }

    auto parameters(int32_t method, const Value& candidate) {
        using Params = std::unique_ptr<n4m_params_t, decltype(&n4m_params_destroy)>;
        n4m_params_t* raw = nullptr;
        check(n4m_params_create(ctx, method, &raw), ctx);
        Params params(raw, n4m_params_destroy);
        static const std::map<std::string, int64_t> operators = {
            {"identity", N4M_OP_IDENTITY}, {"finite_difference", N4M_OP_FINITE_DIFFERENCE},
            {"detrend_poly", N4M_OP_DETREND_POLY},
        };
        std::vector<int64_t> kinds, offsets{0};
        std::vector<double> values;
        for (const auto& op : candidate["params"]["chain"].GetArray()) {
            kinds.push_back(op[0].IsInt() ? op[0].GetInt() : operators.at(op[0].GetString()));
            for (const auto& value : op[1].GetArray()) values.push_back(value.GetDouble());
            offsets.push_back(values.size());
        }
        check(n4m_params_set_int_array(raw, "op_kinds", kinds.data(), kinds.size()), ctx);
        check(n4m_params_set_int_array(raw, "param_offsets", offsets.data(), offsets.size()), ctx);
        check(n4m_params_set_double_array(raw, "chain_params", values.data(), values.size()), ctx);
        const auto& declared = candidate["params"];
        if (declared.HasMember("fit")) {
            const auto& fit = declared["fit"];
            for (const auto* key : {"center_x", "scale_x", "center_y", "scale_y"}) {
                check(n4m_params_set_bool(raw, key, fit[key].GetBool()), ctx);
            }
            check(n4m_params_set_enum(raw, "moment_policy", fit["moment_policy"].GetString()), ctx);
        } else {
            check(n4m_params_set_bool(raw, "scale_x", 0), ctx);
            check(n4m_params_set_bool(raw, "scale_y", 0), ctx);
        }
        return params;
    }

    double score(const Value& candidate, const Value* policy, n4m_fit_inputs_v1_t& inputs) {
        int32_t method;
        check(n4m_method_find("aom_pop.aom_chain_scores", &method), ctx);
        const auto params = parameters(method, candidate);
        const auto* head = candidate["group"].GetString();
        const int64_t chain_offsets[] = {0, candidate["params"]["chain"].Size()};
        check(n4m_params_set_enum(params.get(), "heads", head), ctx);
        check(n4m_params_set_int_array(params.get(), "chain_offsets", chain_offsets, 2), ctx);
        check(n4m_params_set_int(params.get(), "cv", cv), ctx);
        if (policy && policy->HasMember("pls_score_mode")) {
            check(n4m_params_set_enum(params.get(), "pls_score_mode",
                                      (*policy)["pls_score_mode"].GetString()), ctx);
        }
        if (policy && policy->HasMember("moment_policy")) {
            check(n4m_params_set_enum(params.get(), "moment_policy",
                                      (*policy)["moment_policy"].GetString()), ctx);
        }
        const double parameter = candidate["params"]["parameter"].GetDouble();
        const int64_t components = static_cast<int64_t>(parameter);
        if (std::string(head) == "ridge") {
            check(n4m_params_set_double_array(params.get(), "ridge_lambdas", &parameter, 1), ctx);
        } else {
            check(n4m_params_set_int_array(params.get(), "pls_components", &components, 1), ctx);
        }
        n4m_method_result_t* raw = nullptr;
        check(n4m_procedure_run(ctx, method, params.get(), &inputs, &raw), ctx);
        std::unique_ptr<n4m_method_result_t, decltype(&n4m_method_result_destroy)>
            result(raw, n4m_method_result_destroy);
        const double* table = nullptr;
        int64_t rows, cols;
        check(n4m_method_result_get_double_matrix(raw, "candidate_scores", &table, &rows, &cols), ctx);
        if (rows != 1 || cols < 5) throw std::runtime_error("Unexpected score table shape");
        return table[4];
    }

    void refit(const Value& candidate, n4m_fit_inputs_v1_t& inputs) {
        int32_t method;
        check(n4m_method_find("aom_pop.aom_chain_fixed_fit", &method), ctx);
        const auto params = parameters(method, candidate);
        check(n4m_params_set_enum(params.get(), "head", candidate["group"].GetString()), ctx);
        check(n4m_params_set_double(params.get(), "param",
                                    candidate["params"]["parameter"].GetDouble()), ctx);
        n4m_estimator_t* raw = nullptr;
        check(n4m_estimator_create(ctx, "aom_pop.aom_chain_fixed_fit", params.get(), &raw), ctx);
        model.reset(raw);
        check(n4m_estimator_fit(ctx, raw, &inputs), ctx);
        const auto holdout = parse(read(std::getenv("AOM_HOLDOUT")));
        std::vector<double> testing, prediction(holdout.Size());
        for (const auto& row : holdout.GetArray()) {
            for (const auto& value : row.GetArray()) testing.push_back(value.GetDouble());
        }
        auto query = matrix(testing, holdout.Size(), width);
        auto output = matrix(prediction, holdout.Size(), 1);
        check(n4m_estimator_predict(ctx, raw, &query, &output), ctx);
        StringBuffer buffer;
        Writer<StringBuffer> writer(buffer);
        writer.StartArray();
        for (const auto value : prediction) writer.Double(value);
        writer.EndArray();
        std::ofstream(std::getenv("AOM_PREDICTIONS")) << buffer.GetString();
    }

    static DagMlStatusCode invoke(void* opaque, DagMlBytesView input, DagMlBytesView* output) {
        try {
            auto& self = *static_cast<Controller*>(opaque);
            const auto task = parse({reinterpret_cast<const char*>(input.ptr), input.len});
            const std::string operation = task["operation"].GetString();
            Document reply(kObjectType);
            auto& allocator = reply.GetAllocator();
            reply.AddMember("fold_set_fingerprint", Value(task["fold_set_fingerprint"], allocator), allocator);
            if (operation == "plan") {
                self.scope = task["fold_set_fingerprint"].GetString();
                self.plan(task["fold_set"]);
                reply.AddMember("operation", "ready", allocator);
            } else {
                if (self.scope != task["fold_set_fingerprint"].GetString()) {
                    throw std::runtime_error("Mismatched callback scope");
                }
                auto x = matrix(self.x, self.y.size(), self.width);
                auto y = matrix(self.y, self.y.size(), 1);
                n4m_fit_inputs_v1_t inputs{};
                inputs.struct_size = sizeof(inputs);
                inputs.X = &x;
                inputs.Y = &y;
                if (operation == "refit") {
                    const auto& candidate = task["candidate"];
                    self.refit(candidate, inputs);
                    reply.AddMember("operation", "fitted", allocator);
                    reply.AddMember("candidate_id", Value(candidate["id"], allocator), allocator);
                    const auto model = parse(R"({"handle":1,"kind":"model","owner_controller":"controller:methods.aom"})");
                    reply.AddMember("model", Value(model, allocator), allocator);
                } else {
                    if (operation != "screen" && operation != "exact_score") {
                        throw std::runtime_error("Unknown callback operation");
                    }
                    inputs.fold_ids = self.fold_ids.data();
                    inputs.n_fold_ids = self.fold_ids.size();
                    Value scores(kArrayType);
                    for (const auto& candidate : task["candidates"].GetArray()) {
                        const auto loss = self.score(candidate, task.HasMember("policy") ? &task["policy"] : nullptr, inputs);
                        Value score(kObjectType);
                        score.AddMember("candidate_id", Value(candidate["id"], allocator), allocator);
                        score.AddMember("loss", loss, allocator);
                        scores.PushBack(score, allocator);
                    }
                    reply.AddMember("operation", "scores", allocator);
                    reply.AddMember("scores", scores, allocator);
                }
            }
            self.reply = encode(reply);
            *output = bytes(self.reply);
            return DAG_ML_STATUS_OK;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return DAG_ML_STATUS_VALIDATION_ERROR;
        }
    }
};

int main(int argc, char** argv) {
    if (argc != 5 || std::string(argv[1]) != "--request" || std::string(argv[3]) != "--output") {
        std::cerr << "Usage: qualify_staged_aom_c --request REQUEST --output OUTPUT\n";
        return 2;
    }
    try {
        Controller controller;
        const auto request = read(argv[2]);
        DagMlString error{};
        DagMlOwnedBytes outcome{};
        const auto status = dagml_execute_staged_selection_json(
            bytes(request), &Controller::invoke, &controller, &outcome, &error);
        if (status != DAG_ML_STATUS_OK) {
            if (error.ptr) std::cerr.write(error.ptr, error.len) << '\n';
            dagml_string_free(error);
            return 1;
        }
        std::ofstream(argv[4]).write(reinterpret_cast<const char*>(outcome.ptr), outcome.len);
        dagml_owned_bytes_free(outcome);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

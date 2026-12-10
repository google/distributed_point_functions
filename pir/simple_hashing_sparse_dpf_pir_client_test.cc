// Copyright 2023 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "pir/simple_hashing_sparse_dpf_pir_client.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/optional.h"
#include "dpf/internal/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "pir/hashing/hash_family_config.pb.h"
#include "pir/private_information_retrieval.pb.h"
#include "pir/prng/aes_128_ctr_seeded_prng.h"
#include "pir/simple_hashed_dpf_pir_database.h"
#include "pir/simple_hashing_sparse_dpf_pir_server.h"
#include "pir/testing/encrypt_decrypt.h"
#include "pir/testing/mock_pir_database.h"
#include "tink/hybrid_encrypt.h"

namespace distributed_point_functions {
namespace {

constexpr int kTestDatabaseNumElements = 1234;
constexpr int kTestDatabaseNumBuckets = 123;
inline constexpr absl::string_view kTestHashFamilySeed = "kTestHashFamilySeed";

using dpf_internal::IsOkAndHolds;
using dpf_internal::StatusIs;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::NotNull;
using ::testing::Optional;
using ::testing::StartsWith;

PirServerPublicParams GetDefaultParams() {
  SimpleHashingParams sh_params;
  sh_params.set_num_buckets(kTestDatabaseNumBuckets);
  *sh_params.mutable_hash_family_config()->mutable_seed() =
      std::string(kTestHashFamilySeed);
  sh_params.mutable_hash_family_config()->set_hash_family(
      HashFamilyConfig::HASH_FAMILY_SHA256);
  PirServerPublicParams params;
  *params.mutable_simple_hashing_sparse_dpf_pir_server_params() =
      std::move(sh_params);
  return params;
}

SimpleHashingSparseDpfPirClient::EncryptHelperRequestFn GetEncrypter() {
  static const auto hybrid_encrypt =
      pir_testing::CreateFakeHybridEncrypt().value();
  auto encrypter = [singleton = hybrid_encrypt.get()](
                       absl::string_view plain_pir_request,
                       absl::string_view context_info) {
    return singleton->Encrypt(plain_pir_request, context_info);
  };
  return encrypter;
}

TEST(SimpleHashingSparseDpfPirClient, CreateFailsIfEncrypterIsNull) {
  PirServerPublicParams params = GetDefaultParams();

  EXPECT_THAT(SimpleHashingSparseDpfPirClient::Create(params, nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("null")));
}

TEST(SimpleHashingSparseDpfPirClient, CreateFailsIfParamsNotValid) {
  PirServerPublicParams params;

  EXPECT_THAT(SimpleHashingSparseDpfPirClient::Create(params, GetEncrypter()),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("valid")));
}

TEST(SimpleHashingSparseDpfPirClient, CreateFailsIfNumBucketsIsZero) {
  PirServerPublicParams params = GetDefaultParams();
  params.mutable_simple_hashing_sparse_dpf_pir_server_params()->set_num_buckets(
      0);

  EXPECT_THAT(
      SimpleHashingSparseDpfPirClient::Create(params, GetEncrypter()),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("positive")));
}

TEST(SimpleHashingSparseDpfPirClient, CreateSucceeds) {
  EXPECT_THAT(SimpleHashingSparseDpfPirClient::Create(GetDefaultParams(),
                                                      GetEncrypter()),
              IsOkAndHolds(NotNull()));
}

class SimpleHashingSparseDpfPirClientTest : public ::testing::Test {
 protected:
  void SetUp() override {
    PirConfig config;
    config.mutable_simple_hashing_sparse_dpf_pir_config()->set_hash_family(
        HashFamilyConfig::HASH_FAMILY_SHA256);
    config.mutable_simple_hashing_sparse_dpf_pir_config()->set_num_buckets(
        kTestDatabaseNumBuckets);
    DPF_ASSERT_OK_AND_ASSIGN(
        SimpleHashingParams params,
        SimpleHashingSparseDpfPirServer::GenerateParams(config));
    DPF_ASSERT_OK_AND_ASSIGN(keys_, pir_testing::GenerateCountingStrings(
                                        kTestDatabaseNumElements, "Key "));
    DPF_ASSERT_OK_AND_ASSIGN(values_, pir_testing::GenerateCountingStrings(
                                          kTestDatabaseNumElements, "Value "));
    std::vector<std::pair<std::string, std::string>> pairs;
    for (int i = 0; i < kTestDatabaseNumElements; ++i) {
      pairs.emplace_back(keys_[i], values_[i]);
    }
    SimpleHashedDpfPirDatabase::Builder builder, builder1;
    builder.SetParams(params);
    builder1.SetParams(params);
    DPF_ASSERT_OK_AND_ASSIGN(
        auto database,
        pir_testing::CreateFakeDatabase<SimpleHashedDpfPirDatabase>(pairs,
                                                                    &builder));
    DPF_ASSERT_OK_AND_ASSIGN(
        auto database1,
        pir_testing::CreateFakeDatabase<SimpleHashedDpfPirDatabase>(pairs,
                                                                    &builder1));
    DPF_ASSERT_OK_AND_ASSIGN(leader_,
                             SimpleHashingSparseDpfPirServer::CreateLeader(
                                 params, std::move(database),
                                 [this](auto request, auto while_waiting) {
                                   while_waiting();
                                   return helper_->HandleRequest(request);
                                 }));

    DPF_ASSERT_OK_AND_ASSIGN(auto decrypter,
                             pir_testing::CreateFakeHybridDecrypt());
    DPF_ASSERT_OK_AND_ASSIGN(
        helper_, SimpleHashingSparseDpfPirServer::CreateHelper(
                     params, std::move(database1),
                     [decrypter = std::move(decrypter)](auto encrypted_request,
                                                        auto context_string) {
                       return decrypter->Decrypt(encrypted_request,
                                                 context_string);
                     }));
    DPF_ASSERT_OK_AND_ASSIGN(client_,
                             SimpleHashingSparseDpfPirClient::Create(
                                 leader_->GetPublicParams(), GetEncrypter()));
  }
  std::unique_ptr<SimpleHashingSparseDpfPirClient> client_;
  std::unique_ptr<SimpleHashingSparseDpfPirServer> leader_, helper_;
  std::vector<std::string> keys_, values_;
};

TEST_F(SimpleHashingSparseDpfPirClientTest,
       FailsIfResponseIsNotADpfPirResponse) {
  PirResponse response;
  PirRequestClientState client_state;
  client_state.mutable_simple_hashing_sparse_dpf_pir_request_client_state();

  EXPECT_THAT(client_->HandleResponse(response, client_state),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("valid DpfPirResponse")));
}

TEST_F(SimpleHashingSparseDpfPirClientTest,
       FailsIfResponseIsNotASimpleHashingSparseDpfPirRequestClientState) {
  PirResponse response;
  response.mutable_dpf_pir_response();
  PirRequestClientState client_state;

  EXPECT_THAT(
      client_->HandleResponse(response, client_state),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("valid SimpleHashingSparseDpfPirRequestClientState")));
}

TEST_F(SimpleHashingSparseDpfPirClientTest, FailsIfNumberOfResponsesIsWrong) {
  std::vector<std::string> queries = {"Key 1", "Key 2"};
  PirRequest request;
  PirRequestClientState client_state;
  DPF_ASSERT_OK_AND_ASSIGN(std::tie(request, client_state),
                           client_->CreateRequest(queries));
  DPF_ASSERT_OK_AND_ASSIGN(PirResponse response,
                           leader_->HandleRequest(request));

  response.mutable_dpf_pir_response()->mutable_masked_response()->RemoveLast();

  EXPECT_THAT(client_->HandleResponse(response, client_state),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Number of responses")));
}

TEST_F(SimpleHashingSparseDpfPirClientTest, EndToEndSucceeds) {
  std::vector<std::string> queries = {"Key 1", "Key", "Key 42"};

  PirRequest request;
  PirRequestClientState client_state;
  DPF_ASSERT_OK_AND_ASSIGN(std::tie(request, client_state),
                           client_->CreateRequest(queries));
  DPF_ASSERT_OK_AND_ASSIGN(PirResponse response,
                           leader_->HandleRequest(request));
  DPF_ASSERT_OK_AND_ASSIGN(std::vector<absl::optional<std::string>> result,
                           client_->HandleResponse(response, client_state));

  EXPECT_EQ(result.size(), queries.size());
  EXPECT_THAT(result[0], Optional(StartsWith(values_[1])));
  EXPECT_EQ(result[1], absl::nullopt);
  EXPECT_THAT(result[2], Optional(StartsWith(values_[42])));
}

TEST_F(SimpleHashingSparseDpfPirClientTest,
       EndToEndSucceedsWithoutFingerprintForBackwardsCompatibility) {
  std::vector<std::string> queries = {"Key 1", "Key", "Key 42"};

  PirRequest request;
  PirRequestClientState client_state;
  DPF_ASSERT_OK_AND_ASSIGN(std::tie(request, client_state),
                           client_->CreateRequest(queries));

  request.mutable_dpf_pir_request()
      ->mutable_leader_request()
      ->mutable_plain_request()
      ->clear_seed_fingerprint();

  DPF_ASSERT_OK_AND_ASSIGN(PirResponse response,
                           leader_->HandleRequest(request));
  DPF_ASSERT_OK_AND_ASSIGN(std::vector<absl::optional<std::string>> result,
                           client_->HandleResponse(response, client_state));

  EXPECT_EQ(result.size(), queries.size());
  EXPECT_THAT(result[0], Optional(StartsWith(values_[1])));
  EXPECT_EQ(result[1], absl::nullopt);
  EXPECT_THAT(result[2], Optional(StartsWith(values_[42])));
}

absl::StatusOr<PirResponse> MakeMaskedResponseForRawBuckets(
    const PirRequestClientState& client_state,
    const std::vector<std::string>& raw_buckets) {
  auto prng = Aes128CtrSeededPrng::Create(
      client_state.simple_hashing_sparse_dpf_pir_request_client_state()
          .one_time_pad_seed());
  if (!prng.ok()) {
    return prng.status();
  }
  PirResponse response;
  for (const std::string& raw_bucket : raw_buckets) {
    std::string masked = raw_bucket;
    std::string otp = (*prng)->GetRandomBytes(masked.size());
    for (size_t i = 0; i < masked.size(); ++i) {
      masked[i] ^= otp[i];
    }
    response.mutable_dpf_pir_response()->add_masked_response(std::move(masked));
  }
  return response;
}

TEST_F(SimpleHashingSparseDpfPirClientTest,
       FailsIfBucketHasMoreKeysThanValues) {
  PirRequest request;
  PirRequestClientState client_state;
  DPF_ASSERT_OK_AND_ASSIGN(std::tie(request, client_state),
                           client_->CreateRequest({"Key 1"}));

  // Include the queried key at an index >= values_size().
  HashedPirDatabaseBucket bucket;
  bucket.add_keys("Other Key");
  bucket.add_keys("Key 1");
  bucket.add_values("Other Value");
  DPF_ASSERT_OK_AND_ASSIGN(PirResponse response,
                           MakeMaskedResponseForRawBuckets(
                               client_state, {bucket.SerializeAsString()}));

  EXPECT_THAT(client_->HandleResponse(response, client_state),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("mismatched keys and values")));
}

TEST_F(SimpleHashingSparseDpfPirClientTest,
       FailsIfBucketHasFewerKeysThanValues) {
  PirRequest request;
  PirRequestClientState client_state;
  DPF_ASSERT_OK_AND_ASSIGN(std::tie(request, client_state),
                           client_->CreateRequest({"Key 1"}));

  HashedPirDatabaseBucket bucket;
  bucket.add_keys("Key 1");
  bucket.add_values("Value 1");
  bucket.add_values("Extra Value");
  DPF_ASSERT_OK_AND_ASSIGN(PirResponse response,
                           MakeMaskedResponseForRawBuckets(
                               client_state, {bucket.SerializeAsString()}));

  EXPECT_THAT(client_->HandleResponse(response, client_state),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("mismatched keys and values")));
}

TEST_F(SimpleHashingSparseDpfPirClientTest, FailsIfBucketWireFormatIsInvalid) {
  PirRequest request;
  PirRequestClientState client_state;
  DPF_ASSERT_OK_AND_ASSIGN(std::tie(request, client_state),
                           client_->CreateRequest({"Key 1"}));

  // Truncated length-delimited field 1 (\x0a followed by EOF).
  DPF_ASSERT_OK_AND_ASSIGN(
      PirResponse response,
      MakeMaskedResponseForRawBuckets(client_state, {std::string("\x0a", 1)}));

  EXPECT_THAT(client_->HandleResponse(response, client_state),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Failed to parse HashedPirDatabaseBucket")));
}

TEST_F(SimpleHashingSparseDpfPirClientTest,
       FailsIfBucketEndsWithUnexpectedTag) {
  PirRequest request;
  PirRequestClientState client_state;
  DPF_ASSERT_OK_AND_ASSIGN(std::tie(request, client_state),
                           client_->CreateRequest({"Key 1"}));

  // Wire tag 0x0c (field 1, END_GROUP) followed by zero padding.
  DPF_ASSERT_OK_AND_ASSIGN(PirResponse response,
                           MakeMaskedResponseForRawBuckets(
                               client_state, {std::string("\x0c\x00\x00", 3)}));

  EXPECT_THAT(client_->HandleResponse(response, client_state),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Failed to parse HashedPirDatabaseBucket")));
}

TEST_F(SimpleHashingSparseDpfPirClientTest,
       FailsIfBucketHasNonZeroTrailingBytes) {
  PirRequest request;
  PirRequestClientState client_state;
  DPF_ASSERT_OK_AND_ASSIGN(std::tie(request, client_state),
                           client_->CreateRequest({"Key 1"}));

  HashedPirDatabaseBucket bucket;
  bucket.add_keys("Key 1");
  bucket.add_values("Value 1");
  std::string raw = bucket.SerializeAsString();
  raw.push_back('\0');
  raw.push_back('\x01');
  DPF_ASSERT_OK_AND_ASSIGN(
      PirResponse response,
      MakeMaskedResponseForRawBuckets(client_state, {raw}));

  EXPECT_THAT(client_->HandleResponse(response, client_state),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Failed to parse HashedPirDatabaseBucket")));
}

TEST_F(SimpleHashingSparseDpfPirClientTest,
       FailsIfBucketExceedsRecursionLimit) {
  PirRequest request;
  PirRequestClientState client_state;
  DPF_ASSERT_OK_AND_ASSIGN(std::tie(request, client_state),
                           client_->CreateRequest({"Key 1"}));

  // Unknown field 15 START_GROUP (0x7b) / END_GROUP (0x7c) nested within the
  // CodedInputStream recursion limit of 16 parses cleanly.
  std::string shallow_groups = std::string(8, '\x7b') + std::string(8, '\x7c');
  DPF_ASSERT_OK_AND_ASSIGN(
      PirResponse shallow_response,
      MakeMaskedResponseForRawBuckets(client_state, {shallow_groups}));
  EXPECT_THAT(client_->HandleResponse(shallow_response, client_state),
              IsOkAndHolds(ElementsAre(std::nullopt)));

  // Depth 20 exceeds the recursion limit of 16 while staying below the default
  // limit of 100.
  std::string deep_groups = std::string(20, '\x7b') + std::string(20, '\x7c');
  DPF_ASSERT_OK_AND_ASSIGN(
      PirResponse deep_response,
      MakeMaskedResponseForRawBuckets(client_state, {deep_groups}));

  EXPECT_THAT(client_->HandleResponse(deep_response, client_state),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Failed to parse HashedPirDatabaseBucket")));
}

TEST_F(SimpleHashingSparseDpfPirClientTest,
       SucceedsForZeroPaddedAndEmptyBuckets) {
  PirRequest request;
  PirRequestClientState client_state;
  DPF_ASSERT_OK_AND_ASSIGN(
      std::tie(request, client_state),
      client_->CreateRequest({"Key 1", "Key 2", "Missing Key"}));

  HashedPirDatabaseBucket exact_bucket;
  exact_bucket.add_keys("Key 1");
  exact_bucket.add_values("Value 1");

  HashedPirDatabaseBucket padded_bucket;
  padded_bucket.add_keys("Key 2");
  padded_bucket.add_values("Value 2");
  std::string padded_raw = padded_bucket.SerializeAsString();
  padded_raw.append(8, '\0');

  std::string empty_raw(8, '\0');

  DPF_ASSERT_OK_AND_ASSIGN(PirResponse response,
                           MakeMaskedResponseForRawBuckets(
                               client_state, {exact_bucket.SerializeAsString(),
                                              padded_raw, empty_raw}));

  EXPECT_THAT(client_->HandleResponse(response, client_state),
              IsOkAndHolds(ElementsAre(Optional(Eq("Value 1")),
                                       Optional(Eq("Value 2")), std::nullopt)));
}

}  // namespace
}  // namespace distributed_point_functions

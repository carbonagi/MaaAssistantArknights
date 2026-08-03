#include "MultiMatcher.h"

#include <ranges>
#include <utility>

#include "MaaUtils/NoWarningCV.hpp"

#include "Config/TaskData.h"
#include "Config/TemplResource.h"
#include "Utils/DebugImageHelper.hpp"
#include "Utils/Logger.hpp"
#include "Vision/Matcher.h"

using namespace asst;

MultiMatcher::ResultsVecOpt MultiMatcher::analyze() const
{
    if (m_roi.empty()) {
        return std::nullopt;
    }
    auto match_results = Matcher::preproc_and_match(make_roi(m_image, m_roi), m_params);

    // TEMP DEBUG: Recruit 公招调试 - 保存 ROI 裁剪图，并输出最高匹配分数（即使结果为空）
    for (size_t index = 0; index < match_results.size(); ++index) {
        const auto& [matched, templ, templ_name, _] = match_results[index];
        if (templ_name != "RecruitTimerDecrement.png") {
            continue;
        }
        utils::save_debug_image(
            make_roi(m_image, m_roi), utils::path("debug") / "recruit_match", true, "", "timer_roi");
        if (!matched.empty()) {
            double max_val = 0.0;
            cv::minMaxLoc(matched, nullptr, &max_val);
            Log.trace("TEMP DEBUG RecruitTimerDecrement best score:", max_val);
        }
        break;
    }

    std::vector<Result> results;
    for (size_t index = 0; index < match_results.size(); ++index) {
        const auto& [matched, templ, templ_name, _] = match_results[index];
        if (matched.empty()) {
            continue;
        }

        double threshold = m_params.templ_thres[index];
        int min_distance = (std::min)(templ.cols, templ.rows) / 2;
        for (int i = 0; i != matched.rows; ++i) {
            for (int j = 0; j != matched.cols; ++j) {
                auto value = matched.at<float>(i, j);
                if (value < threshold || std::isnan(value) || std::isinf(value)) {
                    continue;
                }

                Rect rect(j + m_roi.x, i + m_roi.y, templ.cols, templ.rows);
                bool need_push = true;
                // 如果有两个点离得太近，只取里面得分高的那个
                // 一般相邻的都是刚刚push进去的，这里倒序快一点
                for (auto& iter : std::ranges::reverse_view(results)) {
                    if (std::abs(j + m_roi.x - iter.rect.x) >= min_distance ||
                        std::abs(i + m_roi.y - iter.rect.y) >= min_distance) {
                        continue;
                    }

                    if (iter.score < value) {
                        iter.rect = rect;
                        iter.score = value;
                        iter.templ_name = templ_name;
                    } // else 这个点就放弃了
                    need_push = false;
                    break;
                }
                if (need_push) {
                    Result tmp;
                    tmp.rect = rect;
                    tmp.score = value;
                    tmp.templ_name = templ_name;
                    results.emplace_back(std::move(tmp));
                }
            }
        }
    }

    if (results.empty()) {
        return std::nullopt;
    }

#ifdef ASST_DEBUG
    for (const auto& rect : results) {
        cv::rectangle(m_image_draw, make_rect<cv::Rect>(rect.rect), cv::Scalar(0, 0, 255), 2);
        cv::putText(
            m_image_draw,
            std::to_string(rect.score),
            cv::Point(rect.rect.x, rect.rect.y),
            1,
            1,
            cv::Scalar(0, 0, 255));
    }
#endif

    if (m_log_tracing) {
        Log.trace("multi_match | ", "result:", results, "roi:", m_roi);
    }

    // TEMP DEBUG: Recruit 公招调试 - 保存匹配结果图（画框标出匹配位置）
    for (const auto& [matched, templ, templ_name, _] : match_results) {
        if (templ_name != "RecruitTimerDecrement.png") {
            continue;
        }
        cv::Mat draw = m_image.clone();
        for (const auto& r : results) {
            cv::rectangle(draw, make_rect<cv::Rect>(r.rect), cv::Scalar(0, 0, 255), 2);
            cv::putText(
                draw,
                std::to_string(r.score),
                cv::Point(r.rect.x, r.rect.y - 5),
                cv::FONT_HERSHEY_SIMPLEX,
                0.5,
                cv::Scalar(0, 0, 255),
                1);
        }
        utils::save_debug_image(draw, utils::path("debug") / "recruit_match", true, "", "timer_result");
        break;
    }

    // FIXME: 老接口太难重构了，先弄个这玩意兼容下，后续慢慢全删掉
    m_result = std::move(results);
    return m_result;
}

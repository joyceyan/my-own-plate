import StoreKit
import SwiftUI

/// Native paywall shown at the end of onboarding.
///
/// Soft paywall: the user can close it and continue on the free tier. `onFinish`
/// is called after a successful purchase/restore or when the user closes it.
struct PaywallView: View {
    @Environment(SubscriptionService.self) var subscriptions
    @Environment(\.openURL) private var openURL

    let onFinish: () -> Void

    @State private var selectedProductID = SubscriptionService.yearlyProductID
    @State private var trialEligible = false
    @State private var isPurchasing = false
    @State private var errorMessage: String?

    private static let termsURL = URL(string: "https://www.apple.com/legal/internet-services/itunes/dev/stdeula/")!
    private static let privacyURL = URL(string: "https://joyceyan.github.io/docs/myownplate-privacy-policy.html")!

    private var selectedProduct: Product? {
        subscriptions.products.first { $0.id == selectedProductID }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Spacer()
                Button {
                    onFinish()
                } label: {
                    Image(systemName: "xmark")
                        .font(.body.weight(.semibold))
                        .foregroundStyle(Theme.textTertiary)
                        .frame(width: 36, height: 36)
                }
                .accessibilityLabel("Close")
                .disabled(isPurchasing)
            }
            .padding(.horizontal, 12)
            .padding(.top, 8)

            ScrollView {
                VStack(spacing: 28) {
                    header
                    features
                    plans
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 16)
            }

            footer
        }
        .background(Theme.background)
        .task {
            await subscriptions.loadProducts()
            await updateTrialEligibility()
        }
        .onChange(of: selectedProductID) {
            Task { await updateTrialEligibility() }
        }
        .alert("Something went wrong", isPresented: Binding(
            get: { errorMessage != nil },
            set: { if !$0 { errorMessage = nil } }
        )) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(errorMessage ?? "")
        }
    }

    // MARK: - Header

    private var header: some View {
        VStack(spacing: 12) {
            Image(systemName: "fork.knife.circle.fill")
                .font(.system(size: 64))
                .foregroundStyle(Theme.accent)
            Text("Unlock MyOwnPlate Pro")
                .font(.title.weight(.bold))
                .foregroundStyle(Theme.textPrimary)
                .multilineTextAlignment(.center)
            Text("Hit your goals faster with unlimited AI meal tracking")
                .font(.subheadline)
                .foregroundStyle(Theme.textSecondary)
                .multilineTextAlignment(.center)
        }
        .padding(.top, 8)
    }

    // MARK: - Features

    private var features: some View {
        VStack(alignment: .leading, spacing: 16) {
            featureRow(icon: "camera.fill", color: Theme.calories,
                       title: "Unlimited photo scans", detail: "Snap any meal for instant calories and macros")
            featureRow(icon: "chart.line.uptrend.xyaxis", color: Theme.protein,
                       title: "Full history and trends", detail: "See how you're tracking against your plan")
            featureRow(icon: "slider.horizontal.3", color: Theme.carbs,
                       title: "Custom macro targets", detail: "Fine-tune your plan as your goals change")
            featureRow(icon: "lock.shield.fill", color: Theme.fat,
                       title: "100% on-device", detail: "Your photos never leave your iPhone")
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func featureRow(icon: String, color: Color, title: String, detail: String) -> some View {
        HStack(alignment: .top, spacing: 14) {
            Image(systemName: icon)
                .font(.body)
                .foregroundStyle(color)
                .frame(width: 28)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(.body.weight(.semibold))
                    .foregroundStyle(Theme.textPrimary)
                Text(detail)
                    .font(.footnote)
                    .foregroundStyle(Theme.textSecondary)
            }
        }
    }

    // MARK: - Plans

    @ViewBuilder
    private var plans: some View {
        if subscriptions.isLoadingProducts && subscriptions.products.isEmpty {
            ProgressView()
                .tint(.white)
                .frame(maxWidth: .infinity, minHeight: 140)
        } else if subscriptions.products.isEmpty {
            Text(subscriptions.loadError ?? "Subscriptions are unavailable right now.")
                .font(.footnote)
                .foregroundStyle(Theme.textSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: .infinity, minHeight: 140)
        } else {
            VStack(spacing: 12) {
                ForEach(subscriptions.products, id: \.id) { product in
                    planRow(product)
                }
            }
        }
    }

    private func planRow(_ product: Product) -> some View {
        let selected = product.id == selectedProductID
        let isYearly = product.id == SubscriptionService.yearlyProductID

        return Button {
            selectedProductID = product.id
        } label: {
            HStack(spacing: 14) {
                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                    .font(.title3)
                    .foregroundStyle(selected ? Theme.accent : Theme.textTertiary)

                VStack(alignment: .leading, spacing: 2) {
                    Text(isYearly ? "Yearly" : "Monthly")
                        .font(.body.weight(.semibold))
                        .foregroundStyle(Theme.textPrimary)
                    Text(planSubtitle(product, isYearly: isYearly))
                        .font(.footnote)
                        .foregroundStyle(Theme.textSecondary)
                }

                Spacer()

                Text(product.displayPrice)
                    .font(.system(.body, design: .rounded, weight: .bold))
                    .foregroundStyle(Theme.textPrimary)
            }
            .padding(16)
            .background(selected ? Theme.accent.opacity(0.15) : Theme.cardBackground)
            .clipShape(RoundedRectangle(cornerRadius: 14))
            .overlay(
                RoundedRectangle(cornerRadius: 14)
                    .stroke(selected ? Theme.accent : Color.clear, lineWidth: 1.5)
            )
            .overlay(alignment: .topTrailing) {
                if isYearly {
                    Text("BEST VALUE")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(Theme.background)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(Theme.carbs)
                        .clipShape(Capsule())
                        .offset(x: -12, y: -10)
                }
            }
        }
        .disabled(isPurchasing)
    }

    private func planSubtitle(_ product: Product, isYearly: Bool) -> String {
        if isYearly {
            let perMonth = (product.price / 12).formatted(product.priceFormatStyle)
            return "\(perMonth)/mo, billed yearly"
        }
        return "Billed monthly"
    }

    // MARK: - Footer

    private var footer: some View {
        VStack(spacing: 12) {
            Button {
                Task { await purchaseSelected() }
            } label: {
                ZStack {
                    Text(ctaTitle)
                        .opacity(isPurchasing ? 0 : 1)
                    if isPurchasing {
                        ProgressView().tint(Theme.background)
                    }
                }
                .font(.headline)
                .frame(maxWidth: .infinity)
                .padding(.vertical, 16)
                .background(selectedProduct == nil ? Color.white.opacity(0.3) : Color.white)
                .foregroundStyle(Theme.background)
                .clipShape(RoundedRectangle(cornerRadius: 14))
            }
            .disabled(selectedProduct == nil || isPurchasing)

            Text(disclosure)
                .font(.caption2)
                .foregroundStyle(Theme.textTertiary)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)

            HStack(spacing: 16) {
                Button("Restore Purchases") {
                    Task { await restore() }
                }
                Button("Terms of Use") {
                    openURL(Self.termsURL)
                }
                Button("Privacy Policy") {
                    openURL(Self.privacyURL)
                }
            }
            .font(.caption)
            .foregroundStyle(Theme.textSecondary)
            .disabled(isPurchasing)
        }
        .padding(.horizontal, 20)
        .padding(.top, 12)
        .padding(.bottom, 24)
    }

    private var trialDescription: String? {
        guard trialEligible,
              let offer = selectedProduct?.subscription?.introductoryOffer,
              offer.paymentMode == .freeTrial else { return nil }
        return Self.describe(offer.period)
    }

    private var ctaTitle: String {
        if let trial = trialDescription {
            return "Start \(trial) free trial"
        }
        return "Continue"
    }

    private var disclosure: String {
        guard let product = selectedProduct else { return "" }
        let period = product.id == SubscriptionService.yearlyProductID ? "year" : "month"
        let renew = "\(product.displayPrice)/\(period). Auto-renews until cancelled. Cancel anytime in Settings."
        if let trial = trialDescription {
            return "Free for \(trial), then \(renew)"
        }
        return renew
    }

    private static func describe(_ period: Product.SubscriptionPeriod) -> String {
        let unit: String
        switch period.unit {
        case .day: unit = period.value == 7 ? "week" : "day"
        case .week: unit = "week"
        case .month: unit = "month"
        case .year: unit = "year"
        @unknown default: unit = "period"
        }
        if period.unit == .day && period.value == 7 { return "1-week" }
        return "\(period.value)-\(unit)"
    }

    // MARK: - Actions

    private func updateTrialEligibility() async {
        guard let subscription = selectedProduct?.subscription else {
            trialEligible = false
            return
        }
        trialEligible = await subscription.isEligibleForIntroOffer
    }

    private func purchaseSelected() async {
        guard let product = selectedProduct else { return }
        isPurchasing = true
        defer { isPurchasing = false }
        do {
            if try await subscriptions.purchase(product) {
                onFinish()
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func restore() async {
        isPurchasing = true
        defer { isPurchasing = false }
        do {
            try await subscriptions.restore()
            if subscriptions.isPro {
                onFinish()
            } else {
                errorMessage = "No active subscription was found for this Apple ID."
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}

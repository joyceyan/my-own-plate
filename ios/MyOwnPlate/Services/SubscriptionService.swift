import Foundation
import StoreKit

/// StoreKit 2 wrapper for the MyOwnPlate Pro subscription.
///
/// Loads the subscription products, handles purchase and restore, and keeps
/// `isPro` in sync with the user's current entitlements. In the simulator the
/// products come from `MyOwnPlate.storekit` (wired into the scheme in project.yml).
@MainActor
@Observable
final class SubscriptionService {
    static let yearlyProductID = "com.myownplate.pro_yearly"
    static let monthlyProductID = "com.myownplate.pro_monthly"
    static let productIDs = [yearlyProductID, monthlyProductID]

    private(set) var products: [Product] = []
    private(set) var isPro = false
    private(set) var isLoadingProducts = false
    private(set) var loadError: String?

    private var updatesTask: Task<Void, Never>?

    init() {
        updatesTask = Task { [weak self] in
            for await update in Transaction.updates {
                if case .verified(let transaction) = update {
                    await transaction.finish()
                }
                await self?.refreshEntitlements()
            }
        }
    }

    var yearly: Product? { products.first { $0.id == Self.yearlyProductID } }
    var monthly: Product? { products.first { $0.id == Self.monthlyProductID } }

    func loadProducts() async {
        guard products.isEmpty, !isLoadingProducts else { return }
        isLoadingProducts = true
        loadError = nil
        defer { isLoadingProducts = false }
        do {
            let loaded = try await Product.products(for: Self.productIDs)
            // Keep a stable order: yearly first, then monthly.
            products = Self.productIDs.compactMap { id in loaded.first { $0.id == id } }
            if products.isEmpty {
                loadError = "Subscriptions are unavailable right now."
            }
        } catch {
            loadError = error.localizedDescription
        }
        await refreshEntitlements()
    }

    /// Returns true if the purchase completed and the user is now Pro.
    func purchase(_ product: Product) async throws -> Bool {
        let result = try await product.purchase()
        switch result {
        case .success(.verified(let transaction)):
            await transaction.finish()
            await refreshEntitlements()
            return isPro
        case .success(.unverified):
            return false
        case .pending, .userCancelled:
            return false
        @unknown default:
            return false
        }
    }

    func restore() async throws {
        try await AppStore.sync()
        await refreshEntitlements()
    }

    func refreshEntitlements() async {
        var active = false
        for await entitlement in Transaction.currentEntitlements {
            if case .verified(let transaction) = entitlement,
               Self.productIDs.contains(transaction.productID),
               transaction.revocationDate == nil {
                active = true
            }
        }
        isPro = active
    }
}

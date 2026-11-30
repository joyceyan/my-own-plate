import SwiftUI

@main
struct MyOwnPlateApp: App {
    @State private var viewModel = FoodAnalysisViewModel()
    @State private var subscriptions = SubscriptionService()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environment(viewModel)
                .environment(subscriptions)
                .task {
                    await subscriptions.refreshEntitlements()
                    #if DEBUG
                    viewModel.mealStore.loadSampleDataIfEmpty()
                    #endif
                    if viewModel.hasCompletedOnboarding {
                        await viewModel.loadModel()
                    }
                }
        }
    }
}
